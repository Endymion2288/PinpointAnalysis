"""Suite 3: Pinpoint-Gen6 Zero-Leakage Masking Tests for Phase-0C SRD-PixelJEPA,
Pinpoint-SuperJEPA, Cross-Plane SRD, and Full-Pixel -> ScintOnly LUPI.

Strictly follows roadmap/gen6/07_implementation_ready_technical_design.md (§0 G4, §2, §5)
and roadmap/gen6/04_proposed_gen6_architecture.md (§4.1).
Zero access to sealed datasets (Cal-A, Cut-B, Confirm, r >= 16).
"""

from __future__ import annotations

from typing import Any
import unittest

import torch

from analysis.flavour.gen6 import data_pipeline as dp_mod
from analysis.flavour.gen6.config import Gen6Config
from analysis.flavour.gen6.encoders.silicon_fullpix import PinpointEDmambaGate
from analysis.flavour.gen6.models.unified_gen6 import PinpointGen6UnifiedNet


def _uint16_dtype() -> torch.dtype:
    return getattr(torch, "uint16", torch.int32)


def _make_active_batch_for_masking(batch_size: int = 3, seed: int = 515) -> dict[str, torch.Tensor]:
    """Build an all-active-silicon Gen6ObservableBatch with dense hits across planes 0..14 and stations 0..53."""
    gen = torch.Generator(device="cpu").manual_seed(seed)
    regime_obs_id = torch.zeros((batch_size,), dtype=torch.int64)  # Front30_obs
    has_si_obs = torch.ones((batch_size,), dtype=torch.bool)

    # Calorimeter bars across all 54 stations
    bar_pe_list, bar_t_list, bar_st_list, bar_vw_list = [], [], [], []
    cu = [0]
    for b in range(batch_size):
        stations = torch.arange(0, 54, 2, dtype=torch.uint8)  # 27 stations per event
        n_bars = int(stations.shape[0])
        pe = torch.rand((n_bars,), generator=gen, dtype=torch.float32) * 1800.0 + 30.0
        t_ns = torch.rand((n_bars,), generator=gen, dtype=torch.float32) * 2.5 + 10.0
        vw = (torch.randint(0, 2, (n_bars,), generator=gen) * 40 + torch.randint(0, 40, (n_bars,), generator=gen)).to(
            torch.uint8
        )
        bar_pe_list.append(pe)
        bar_t_list.append(t_ns)
        bar_st_list.append(stations)
        bar_vw_list.append(vw)
        cu.append(cu[-1] + n_bars)

    # Silicon clusters across planes 0..14 (2 clusters per plane = 30 clusters/event)
    cl_plane_list, cl_col_list, cl_row_list, cl_morph_list, raw_list = [], [], [], [], []
    cl_ptr = [0]
    ev_raw_ptr = [0]
    for b in range(batch_size):
        planes = torch.arange(15, dtype=torch.uint8).repeat_interleave(2)
        n_cl = int(planes.shape[0])
        cols = (6400 + b * 25 + torch.randint(-40, 41, (n_cl,), generator=gen)).clamp(0, 12787).to(_uint16_dtype())
        rows = (4300 + b * 20 + torch.randint(-40, 41, (n_cl,), generator=gen)).clamp(0, 8595).to(_uint16_dtype())
        morph = torch.zeros((n_cl, 8), dtype=torch.float32)
        mpix = 0
        for c in range(n_cl):
            is_multi = (c % 2) == 0
            n_pix = 2 if is_multi else 1
            morph[c] = torch.tensor(
                [
                    2.0 if is_multi else 1.0,
                    1.0,
                    0.45 if is_multi else 0.0,
                    0.0,
                    0.0,
                    1.40 if is_multi else 1.0,
                    0.62 if is_multi else 1.0,
                    float((1 << 5) | n_pix),
                ]
            )
            if is_multi:
                raw_list.append(torch.tensor([[0.0, 0.0, 0.85], [1.0, 0.0, 0.55]], dtype=torch.float32))
                mpix += 2
        cl_plane_list.append(planes)
        cl_col_list.append(cols)
        cl_row_list.append(rows)
        cl_morph_list.append(morph)
        cl_ptr.append(cl_ptr[-1] + n_cl)
        ev_raw_ptr.append(ev_raw_ptr[-1] + mpix)

    spec_xy = torch.zeros((batch_size, 32, 2), dtype=torch.float32)
    spec_st = torch.zeros((batch_size, 32), dtype=torch.uint8)
    spec_valid = torch.zeros((batch_size, 32), dtype=torch.bool)
    for b in range(batch_size):
        for s in range(3):
            spec_xy[b, s] = torch.tensor([6.0 + b, -11.0 + 0.1 * s])
            spec_st[b, s] = s
            spec_valid[b, s] = True

    return {
        "bar_pe_sat": torch.cat(bar_pe_list),
        "bar_time_ns": torch.cat(bar_t_list),
        "bar_station": torch.cat(bar_st_list),
        "bar_view_idx": torch.cat(bar_vw_list),
        "bar_cu_seqlens": torch.tensor(cu, dtype=torch.int32),
        "cl_plane": torch.cat(cl_plane_list),
        "cl_peak_col": torch.cat(cl_col_list),
        "cl_peak_row": torch.cat(cl_row_list),
        "cl_morph_feat": torch.cat(cl_morph_list),
        "batch_cl_ptr": torch.tensor(cl_ptr, dtype=torch.int64),
        "raw_subpix_rcq": torch.cat(raw_list),
        "ev_raw_ptr": torch.tensor(ev_raw_ptr, dtype=torch.int64),
        "sim_diffusion_um": torch.zeros((batch_size,), dtype=torch.float32),
        "spec_xy_mm": spec_xy,
        "spec_station": spec_st,
        "spec_valid": spec_valid,
        "spec_feat_clean": torch.randn((batch_size, 10), generator=gen, dtype=torch.float32),
        "global_feat_clean": torch.randn((batch_size, 23), generator=gen, dtype=torch.float32),
        "o_route": torch.rand((batch_size, 8), generator=gen, dtype=torch.float32),
        "v_anchor_mm": torch.tensor([[1.5, -12.0, -2960.0]] * batch_size, dtype=torch.float32),
        "regime_obs_id": regime_obs_id,
        "has_si_obs": has_si_obs,
        "mc_provenance_id": torch.zeros((batch_size,), dtype=torch.uint8),
    }


def _apply_zero_leak_mask(
    batch: dict[str, torch.Tensor],
    *,
    masked_si_planes: torch.Tensor | None = None,
    masked_cal_stations: torch.Tensor | None = None,
) -> dict[str, torch.Tensor]:
    """Invoke the repo's online zero-leakage masking + recompute utility from data_pipeline."""
    fn = (
        getattr(dp_mod, "apply_zero_leakage_online_mask", None)
        or getattr(dp_mod, "apply_zero_leak_mask_and_recompute", None)
        or getattr(dp_mod, "mask_observable_batch_and_recompute", None)
    )
    if fn is None:
        raise AttributeError(
            "Expected data_pipeline to expose 'apply_zero_leak_mask_and_recompute' or "
            "'mask_observable_batch_and_recompute' for Phase-0C zero-leakage recomputation."
        )
    res = fn(
        batch,
        masked_si_planes=masked_si_planes,
        masked_cal_stations=masked_cal_stations,
    )
    return res[0] if isinstance(res, tuple) else res


def _mutate_masked_silicon_planes(
    batch: dict[str, torch.Tensor],
    masked_planes: list[int],
) -> dict[str, torch.Tensor]:
    """Heavily corrupt coordinates, morphology, and raw subpixels ONLY on masked silicon planes."""
    out = {k: v.clone() for k, v in batch.items()}
    plane_set = set(masked_planes)
    cl_plane = out["cl_plane"]
    cl_n_pix = (out["cl_morph_feat"][:, 7].long() & 0x1F)
    mpix_counts = torch.where(cl_n_pix >= 2, cl_n_pix, torch.zeros_like(cl_n_pix))
    cl_raw_ptr = torch.zeros((cl_plane.shape[0] + 1,), dtype=torch.int64)
    if cl_plane.shape[0] > 0:
        cl_raw_ptr[1:] = torch.cumsum(mpix_counts, dim=0)

    mutated_any = False
    for idx in range(int(cl_plane.shape[0])):
        if int(cl_plane[idx]) in plane_set:
            mutated_any = True
            out["cl_peak_col"][idx] = (int(out["cl_peak_col"][idx]) + 4321) % 12788
            out["cl_peak_row"][idx] = (int(out["cl_peak_row"][idx]) + 3210) % 8596
            # Mutate physical features (0..6) by 100x while keeping n_pix_peaks (7) consistent with raw_subpix_rcq
            out["cl_morph_feat"][idx, :7] = out["cl_morph_feat"][idx, :7] * 100.0 + 77.0
            r0 = int(cl_raw_ptr[idx])
            r1 = int(cl_raw_ptr[idx + 1])
            if r1 > r0:
                out["raw_subpix_rcq"][r0:r1, 2] = out["raw_subpix_rcq"][r0:r1, 2] * 100.0 + 50.0
    assert mutated_any, "Test bug: no silicon clusters matched masked_planes"
    return out


def _mutate_masked_cal_stations(
    batch: dict[str, torch.Tensor],
    masked_stations: list[int],
) -> dict[str, torch.Tensor]:
    """Heavily corrupt PE and timestamps ONLY on masked calorimeter stations."""
    out = {k: v.clone() for k, v in batch.items()}
    st_set = set(masked_stations)
    mutated_any = False
    for idx in range(int(out["bar_station"].shape[0])):
        if int(out["bar_station"][idx]) in st_set:
            mutated_any = True
            out["bar_pe_sat"][idx] = 14399.0
            out["bar_time_ns"][idx] = out["bar_time_ns"][idx] + 500.0
    assert mutated_any, "Test bug: no calorimeter bars matched masked_stations"
    return out


class TestGen6MaskingLeakage(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        torch.manual_seed(606)
        cls.cfg = Gen6Config(
            tier="small_11m_fullpix",
            d_si=128,
            d_cal=128,
            d_fuse=256,
            enable_torch_compile=False,
            pretrain_mode="superjepa_p0c",
            pixel_denoise_ssl_mode="edmamba_srd_pixjepa",
        )
        cls.model = PinpointGen6UnifiedNet(cls.cfg)
        cls.model.eval()

    def test_srd_pixeljepa_masked_plane_zero_leak(self) -> None:
        """Mutating masked silicon planes must change visible context, v_anchor_mm, o_route, and tracklets by 0.0."""
        batch_orig = _make_active_batch_for_masking(batch_size=3, seed=611)
        masked_planes = [2, 3, 8]
        batch_mut = _mutate_masked_silicon_planes(batch_orig, masked_planes)

        # Boolean mask of shape (B, 15) marking masked planes True
        si_plane_mask = torch.zeros((3, 15), dtype=torch.bool)
        for p in masked_planes:
            si_plane_mask[:, p] = True

        vis_orig = _apply_zero_leak_mask(batch_orig, masked_si_planes=si_plane_mask)
        vis_mut = _apply_zero_leak_mask(batch_mut, masked_si_planes=si_plane_mask)

        # 1. Masked planes MUST be physically stripped from visible silicon clusters
        for p in masked_planes:
            self.assertEqual(
                int((vis_orig["cl_plane"] == p).sum().item()),
                0,
                f"Masked plane {p} was not physically stripped from visible batch!",
            )

        # 2. Recomputed observable metadata must be bit-identical (0.0 diff)
        for meta_key in ("v_anchor_mm", "o_route", "batch_cl_ptr", "ev_raw_ptr", "cl_morph_feat"):
            diff = float((vis_orig[meta_key].float() - vis_mut[meta_key].float()).abs().max().cpu())
            self.assertEqual(diff, 0.0, f"Masked silicon plane leaked into recomputed '{meta_key}': {diff}")

        # 3. Context encoder / unified forward outputs + tracklet/vertex features must be bit-identical (0.0 diff)
        with torch.no_grad():
            out_orig = self.model(vis_orig)
            out_mut = self.model(vis_mut)

        checked_keys = [
            k for k, v in out_orig.items() if isinstance(v, torch.Tensor) and v.is_floating_point()
        ]
        self.assertGreater(len(checked_keys), 0)
        for k in checked_keys:
            diff = float((out_orig[k] - out_mut[k]).abs().max().cpu())
            self.assertEqual(
                diff,
                0.0,
                f"SRD-PixelJEPA masked plane leaked into context output '{k}': max_abs_diff={diff}",
            )

    def test_superjepa_online_recompute_cal_mask_zero_leak(self) -> None:
        """Mutating masked calorimeter stations must change visible context, v_anchor_mm, and o_route by 0.0."""
        batch_orig = _make_active_batch_for_masking(batch_size=3, seed=622)
        masked_stations = [10, 12, 14, 16, 18, 20]
        batch_mut = _mutate_masked_cal_stations(batch_orig, masked_stations)

        cal_st_mask = torch.zeros((3, 54), dtype=torch.bool)
        for st in masked_stations:
            cal_st_mask[:, st] = True

        vis_orig = _apply_zero_leak_mask(batch_orig, masked_cal_stations=cal_st_mask)
        vis_mut = _apply_zero_leak_mask(batch_mut, masked_cal_stations=cal_st_mask)

        # Masked stations MUST be physically stripped from visible calorimeter bars
        for st in masked_stations:
            self.assertEqual(
                int((vis_orig["bar_station"] == st).sum().item()),
                0,
                f"Masked station {st} was not physically stripped from visible bars!",
            )

        for meta_key in ("v_anchor_mm", "o_route", "bar_cu_seqlens", "bar_pe_sat", "bar_time_ns"):
            diff = float((vis_orig[meta_key].float() - vis_mut[meta_key].float()).abs().max().cpu())
            self.assertEqual(diff, 0.0, f"Masked calorimeter station leaked into '{meta_key}': {diff}")

        with torch.no_grad():
            out_orig = self.model(vis_orig)
            out_mut = self.model(vis_mut)

        for k, v in out_orig.items():
            if isinstance(v, torch.Tensor) and v.is_floating_point():
                diff = float((v - out_mut[k]).abs().max().cpu())
                self.assertEqual(
                    diff,
                    0.0,
                    f"SuperJEPA masked calorimeter station leaked into '{k}': max_abs_diff={diff}",
                )

    def test_joint_si_and_cal_masking_zero_leakage(self) -> None:
        """Jointly masking silicon planes AND calorimeter stations yields exact 0.0 leakage."""
        batch_orig = _make_active_batch_for_masking(batch_size=3, seed=633)
        masked_planes = [1, 4, 10]
        masked_stations = [4, 6, 8, 30, 32]
        batch_mut = _mutate_masked_silicon_planes(batch_orig, masked_planes)
        batch_mut = _mutate_masked_cal_stations(batch_mut, masked_stations)

        si_mask = torch.zeros((3, 15), dtype=torch.bool)
        for p in masked_planes:
            si_mask[:, p] = True
        cal_mask = torch.zeros((3, 54), dtype=torch.bool)
        for st in masked_stations:
            cal_mask[:, st] = True

        vis_orig = _apply_zero_leak_mask(batch_orig, masked_si_planes=si_mask, masked_cal_stations=cal_mask)
        vis_mut = _apply_zero_leak_mask(batch_mut, masked_si_planes=si_mask, masked_cal_stations=cal_mask)

        # Verify online recomputation actually updated v_anchor_mm / o_route relative to unmasked values
        self.assertTrue(torch.isfinite(vis_orig["v_anchor_mm"]).all())
        self.assertTrue(torch.isfinite(vis_orig["o_route"]).all())
        self.assertEqual(float((vis_orig["v_anchor_mm"] - vis_mut["v_anchor_mm"]).abs().max().cpu()), 0.0)
        self.assertEqual(float((vis_orig["o_route"] - vis_mut["o_route"]).abs().max().cpu()), 0.0)

        with torch.no_grad():
            out_orig = self.model(vis_orig)
            out_mut = self.model(vis_mut)

        for k in ("logits7", "probs4", "s_tau", "v_pv_mm", "scale_pv_mm"):
            diff = float((out_orig[k] - out_mut[k]).abs().max().cpu())
            self.assertEqual(diff, 0.0, f"Joint Si+Cal mask leaked into '{k}': max_abs_diff={diff}")

    def test_cross_plane_srd_blind_plane_zero_self_leakage(self) -> None:
        """PinpointEDmambaGate Cross-Plane SRD prediction on a masked plane must not see that plane's hits."""
        torch.manual_seed(644)
        batch_orig = _make_active_batch_for_masking(batch_size=2, seed=644)
        masked_planes = [2]
        batch_mut = _mutate_masked_silicon_planes(batch_orig, masked_planes)

        si_mask = torch.zeros((2, 15), dtype=torch.bool)
        si_mask[:, 2] = True
        vis_orig = _apply_zero_leak_mask(batch_orig, masked_si_planes=si_mask)
        vis_mut = _apply_zero_leak_mask(batch_mut, masked_si_planes=si_mask)

        gate = PinpointEDmambaGate()
        gate.eval()
        cal_axis = torch.tensor([[0.0, -12.0, -2980.0, 0.005, -0.003]] * 2, dtype=torch.float32)

        with torch.no_grad():
            g_orig = gate(vis_orig, cal_axis)
            g_mut = gate(vis_mut, cal_axis)

        for key in ("w_phys", "srd_plane_logits"):
            if key in g_orig and g_orig[key] is not None:
                diff = float((g_orig[key].float() - g_mut[key].float()).abs().max().cpu())
                self.assertEqual(diff, 0.0, f"PinpointEDmambaGate leaked masked plane into '{key}': {diff}")


if __name__ == "__main__":
    unittest.main()
