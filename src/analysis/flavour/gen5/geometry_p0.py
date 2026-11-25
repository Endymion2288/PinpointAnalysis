"""P0 provenance-gated PINPOINT geometry & physical readout contract for Gen5.

Resolves the verified Pinpoint_G4 `dbbdb51` (official MC 10085-10088) vs HEAD `48a9e3d`
discrepancies proven in Stage 330:
  1. `dbbdb51` exported stale PinpointBlock Z positions in the ROOT `geometry` TTree:
       - PixelSensor[0..11] exported `+10.000 mm` too far downstream (`-2981.995` vs true `-2991.995 mm`).
       - PinpointBlock Scint_V panels (0..5, 18, 31, 44, 57, 70, 83) exported `-16.010 mm` too far
         upstream (`-2995.500` vs true `-2979.490 mm`).
       - PinpointBlock W_back plates (0,2,4,6,8,10, 24,38,52,66,80,94) exported `-6.010 mm` too far
         upstream (`-2990.500` vs true `-2984.490 mm`).
     On `dbbdb51`, this module applies exact provenance-gated physical transport coordinates:
       `z_Si_true[0:12] = z_Si_exp[0:12] - 10.000 mm`
       `z_ScintV_true[PINPOINT_SCINT_PANELS] = z_ScintV_exp[PINPOINT_SCINT_PANELS] + 16.010 mm`
       `z_W_back_true[PINPOINT_W_BACK_INDICES] = z_W_back_exp[PINPOINT_W_BACK_INDICES] + 6.010 mm`
     On future `48a9e3d` samples (where exported TTree already has `z_Si[0] < z_ScintV[0]`),
     identity (`0.0 mm`) shifts are applied automatically.
  2. Causal 54-station stereo pairing (`0 < z_H - z_V <= 15.0 mm`, zero Fortune-boundary mispairing).
  3. 1st-PE exponential scintillator time-walk (`2.1 ns / max(N_PE, 3.0)`) matching `dbbdb51` ScintSD.
  4. Hard spectrometer radial split: In-Bore (`r < 95.0 mm`, B_x = +0.57 T) vs Non-Bore zero-field
     air (`r > 100.0 mm`, matching `dbbdb51`'s absent Sm2Co17 shells without M3 scattering assumptions).
  5. Single-pixel `edep_mip` calibration (`1 MIP = 3.08 keV` median / `2.60 keV` Landau MPV) and
     `N_MAX_CLUSTERS_GEN5 = 4096`.
"""

from __future__ import annotations

from dataclasses import dataclass
import json
from pathlib import Path
from typing import Any

import numpy as np

from analysis.flavour.gen5.seal_and_splits import assert_unsealed_mc8588_path

DEFAULT_GEOMETRY_JSON = Path(
    "/eos/home-x/xcheng/FASER/Pinpoint/results/nextgen_research/stage329_gen4_mc8588/cache/geometry_mc8588.json"
)
DEFAULT_GEOMETRY_ROOT = Path(
    "/eos/project-f/fasersim-bonn/public/pinpoint/data/10085/10085_000.root"
)

PROVENANCE_DBBDB51 = "dbbdb51_mc8588"
PROVENANCE_48A9E3D = "48a9e3d_head"

# Exact dbbdb51 PinpointBlock physical-vs-exported Z shifts (mm)
DBBDB51_SI_Z_SHIFT_MM = -10.000
DBBDB51_SCINT_V_Z_SHIFT_MM = +16.010
DBBDB51_W_BACK_Z_SHIFT_MM = +6.010

# Panel & tungsten indices belonging to the 12 PinpointBlocks (6 Front + 6 Intermediate)
PINPOINT_SCINT_PANELS: tuple[int, ...] = (0, 1, 2, 3, 4, 5, 18, 31, 44, 57, 70, 83)
PINPOINT_W_BACK_INDICES: tuple[int, ...] = (0, 2, 4, 6, 8, 10, 24, 38, 52, 66, 80, 94)

# 54 heterogeneous scintillator stations: 12 X-only + 42 XY doublets
S_FRONT: tuple[int, ...] = (0, 1, 2, 3, 4, 5)
S_INTER: tuple[int, ...] = (12, 19, 26, 33, 40, 47)

# Material & radiation length constants
X0_W_MM = 3.504
LAMBDA_I_W_MM = 99.46
RM_W_MM = 9.30
X0_AL_MM = 88.97
X0_SCINT_MM = 425.4
X0_SI_MM = 93.70
X0_AIR_MM = 303900.0

# Scintillator & SiPM physical readout constants
SPEED_OF_LIGHT_MM_PER_NS = 299.792458
BC408_N_REF = 1.58
WLS_GROUP_VELOCITY_MM_PER_NS = SPEED_OF_LIGHT_MM_PER_NS / BC408_N_REF
BC408_TAU_SCINT_NS = 2.1
BC408_ATTENUATION_MM = 3800.0
SIPM_ETA0_PE_PER_MEV = 400.0
SIPM_EFF_PE_PER_MEV_DBBDB51 = 378.5  # 400 * exp(-210/3800), zero Birks quenching
SIPM_NPIX = 14400.0
SIPM_SAT_FLAG_PE = 13800.0
SIPM_TIME_THR_PE = 3.0
SIPM_TTS_NS = 0.15

# Pixel sensor constants (10 um MOSAIX ITS3 Si; 96.78% 1-pix in dbbdb51)
PIXEL_THR_KEV = 0.360       # 100 e- * 3.6 eV/e-
PIXEL_NOISE_KEV = 0.036     # 10 e- ENC
PIXEL_MIP_MEDIAN_KEV = 3.08  # Empirical median single-MIP deposit in 10 um Si (10085-10088)
PIXEL_MIP_MPV_KEV = 2.60     # Landau MPV in 10 um Si
PIXEL_DOUBLE_MIP_THR = 1.65  # edep_mip >= 1.65 -> 2x MIP gamma->e+e- / merged track tag
N_MAX_CLUSTERS_GEN5 = 4096

# FASER Spectrometer geometry & hard radial zone split
B_FIELD_TESLA = 0.57
MAGNET_BORE_X_MM = 0.0
MAGNET_BORE_Y_MM = -10.0
IN_BORE_R_MAX_MM = 95.0       # Clean magnetic field region (r < 95 mm, 5 mm safety margin)
NON_BORE_R_MIN_MM = 100.0     # Zero-field air in dbbdb51 (r > 100 mm)
MAGNET0_Z_BOUNDS_MM = (-1565.3, -65.3)
MAGNET1_Z_BOUNDS_MM = (137.4, 1137.4)
MAGNET2_Z_BOUNDS_MM = (1337.4, 2337.4)
TRACKER_Z_MM: tuple[float, float, float] = (47.4, 1237.4, 2427.4)
TRACKER_SIGMA_X_MM = 0.58
TRACKER_SIGMA_Y_MM = 0.017
SAGITTA_CONST_GEV_MM = 100.82       # |p [GeV] * s_y [mm]| across Trackers 0/1/2 (M1+M2)
MAGNET0_BEND_CONST_GEV_MM = 221.13  # M0 deflection integral constant (IPT -> Tracker 0)


def scint_time_walk_1st_pe_ns(n_pe: np.ndarray | float, tau_ns: float = BC408_TAU_SCINT_NS) -> np.ndarray | float:
    """1st-PE exponential time-walk matching `dbbdb51` ScintSD (`E[Exp(tau/N)] = tau / max(N, 3)`)."""
    arr = np.asarray(n_pe, dtype=np.float64)
    walk = float(tau_ns) / np.maximum(arr, SIPM_TIME_THR_PE)
    if np.ndim(n_pe) == 0:
        return float(walk)
    return walk


def classify_spectrometer_radial_zone(
    x_mm: np.ndarray | float,
    y_mm: np.ndarray | float,
) -> np.ndarray | int:
    """Classify spectrometer hit radius relative to bore center `(0, -10) mm`:
      `+1`: Clean In-Bore (`r < 95.0 mm`, B_x = +0.57 T)
      ` 0`: Bore Boundary Guard Band (`95.0 <= r <= 100.0 mm`)
      `-1`: Non-Bore (`r > 100.0 mm`, zero-field air in `dbbdb51` / Sm2Co17 shell in `48a9e3d`)
    """
    r = np.hypot(
        np.asarray(x_mm, dtype=np.float64) - MAGNET_BORE_X_MM,
        np.asarray(y_mm, dtype=np.float64) - MAGNET_BORE_Y_MM,
    )
    zone = np.where(r < IN_BORE_R_MAX_MM, 1, np.where(r > NON_BORE_R_MIN_MM, -1, 0)).astype(np.int8)
    if np.ndim(x_mm) == 0 and np.ndim(y_mm) == 0:
        return int(zone)
    return zone


def highland_mcs_sigma_rad(p_gev: np.ndarray | float, dx0: np.ndarray | float) -> np.ndarray | float:
    """Highland multiple Coulomb scattering rms planar angle `theta_0 [rad]` for beta ~ 1."""
    p = np.maximum(np.asarray(p_gev, dtype=np.float64), 0.1)
    x = np.maximum(np.asarray(dx0, dtype=np.float64), 1e-6)
    theta = (0.0136 / p) * np.sqrt(x) * np.maximum(1.0 + 0.038 * np.log(x), 0.1)
    if np.ndim(p_gev) == 0 and np.ndim(dx0) == 0:
        return float(theta)
    return theta


@dataclass(frozen=True)
class Gen5GeometryP0:
    """Immutable P0-remediated PINPOINT geometry contract (dbbdb51-corrected or 48a9e3d-native)."""

    provenance: str
    raw_geometry: dict[str, Any]
    # Silicon pixel tracker (12 target + 3 IPT = 15 planes)
    nx: int
    ny: int
    n_planes: int
    n_target_planes: int
    n_ipt_planes: int
    dx_mm: float
    dy_mm: float
    px_min: float
    px_max: float
    py_min: float
    py_max: float
    x_pix_center: float
    y_pix_center: float
    pixel_z_mm: np.ndarray              # (15,) float64 physical Geant4 Z
    pixel_z_exported_mm: np.ndarray     # (15,) float64 raw TTree Z
    pixel_x0: np.ndarray                # (15,) float64 cumulative X0 at true Z
    # Scintillator calorimeter (96 panels -> 54 causal stations)
    n_bars: int
    bar_pitch_mm: float
    bar_width_mm: float
    x_scint_center: float
    y_scint_center: float
    scint_x_min: float
    scint_x_max: float
    scint_y_min: float
    scint_y_max: float
    bar_x_centers_mm: np.ndarray        # (40,) float64
    bar_y_centers_mm: np.ndarray        # (40,) float64
    scint_panel_z_mm: np.ndarray        # (96,) float64 physical Geant4 Z
    scint_panel_z_exported_mm: np.ndarray  # (96,) float64 raw TTree Z
    n_stations: int                     # 54
    n_doublets: int                     # 42
    station_z_mm: np.ndarray            # (54,) float64
    station_x0: np.ndarray              # (54,) float64
    station_has_y: np.ndarray           # (54,) bool
    panel_to_station: np.ndarray        # (96,) int64
    panel_to_view: np.ndarray           # (96,) int64 (0=vertical X, 1=horizontal Y)
    panel_to_station_view: np.ndarray   # (96, 2) int64
    station_to_doublet: np.ndarray      # (54,) int64 (-1 for X-only)
    pinpoint_scint_stations: np.ndarray  # (12,) int64 -> S_FRONT + S_INTER
    # Tungsten plates (108 x 5.0 mm = 540 mm = 154.11 X0 = 5.43 lambda_I)
    w_x_min_mm: float
    w_x_max_mm: float
    w_y_min_mm: float
    w_y_max_mm: float
    w_thickness_mm: float
    tungsten_z_mm: np.ndarray           # (108,) float64 physical Geant4 Z
    tungsten_z_exported_mm: np.ndarray  # (108,) float64 raw TTree Z
    # Piecewise-linear cumulative X0(z)
    x0_knots_z: np.ndarray
    x0_knots_val: np.ndarray
    total_x0: float
    # Block Z boundaries for region attribution
    front30_z_bounds_mm: tuple[float, float]
    interm_block_z_bounds_mm: np.ndarray  # (6, 2) float64

    def in_silicon_xy(self, x_mm: np.ndarray | float, y_mm: np.ndarray | float) -> np.ndarray | bool:
        x = np.asarray(x_mm, dtype=np.float64)
        y = np.asarray(y_mm, dtype=np.float64)
        m = (x >= self.px_min) & (x <= self.px_max) & (y >= self.py_min) & (y <= self.py_max)
        if np.ndim(x_mm) == 0 and np.ndim(y_mm) == 0:
            return bool(m)
        return m

    def interp_x0(self, z_mm: np.ndarray | float) -> np.ndarray | float:
        val = np.interp(
            np.asarray(z_mm, dtype=np.float64),
            self.x0_knots_z,
            self.x0_knots_val,
            left=float(self.x0_knots_val[0]),
            right=float(self.x0_knots_val[-1]),
        )
        if np.ndim(z_mm) == 0:
            return float(val)
        return val

    def optical_distance_to_sipm(
        self,
        is_horiz: np.ndarray | int,
        x_mm: np.ndarray | float,
        y_mm: np.ndarray | float,
    ) -> np.ndarray | float:
        """Exact optical path length [0, 420] mm from hit (x, y) to SiPM readout edge."""
        half_l = 0.5 * float(self.raw_geometry["scint_detector_width"])
        d_vert = half_l - (np.asarray(y_mm, dtype=np.float64) - self.y_scint_center)
        d_horiz = half_l + (np.asarray(x_mm, dtype=np.float64) - self.x_scint_center)
        res = np.clip(np.where(np.asarray(is_horiz) == 1, d_horiz, d_vert), 0.0, 2.0 * half_l)
        if np.ndim(is_horiz) == 0 and np.ndim(x_mm) == 0 and np.ndim(y_mm) == 0:
            return float(res)
        return res

    def pixel_rc_to_xy_mm(
        self,
        row: np.ndarray | int,
        col: np.ndarray | int,
    ) -> tuple[np.ndarray | float, np.ndarray | float]:
        """Convert 0-based pixel `(row, col)` to world `(x_mm, y_mm)` centered on pixel bin."""
        x = self.px_min + (np.asarray(col, dtype=np.float64) + 0.5) * self.dx_mm
        y = self.py_min + (np.asarray(row, dtype=np.float64) + 0.5) * self.dy_mm
        if np.ndim(row) == 0 and np.ndim(col) == 0:
            return float(x), float(y)
        return x, y

    def true_geometric_region_id(
        self,
        x_mm: np.ndarray | float,
        y_mm: np.ndarray | float,
        z_mm: np.ndarray | float,
    ) -> np.ndarray | int:
        """Training/audit-only true geometric region ID:
          0 = Front30 (inside Si XY, z in [-3000.0, -2819.94])
          1 = Interm150_PPBlk (inside Si XY, within one of 6 intermediate PinpointBlocks)
          2 = Fortune_ScintOnly (inside Si XY, inside FortuneBlocks)
          3 = OuterW_NoSiXY (outside Si XY footprint)
        """
        x = np.asarray(x_mm, dtype=np.float64)
        y = np.asarray(y_mm, dtype=np.float64)
        z = np.asarray(z_mm, dtype=np.float64)
        in_si = np.asarray(self.in_silicon_xy(x, y), dtype=bool)
        in_f30 = (z >= self.front30_z_bounds_mm[0]) & (z <= self.front30_z_bounds_mm[1])
        in_interm = np.zeros_like(in_f30, dtype=bool)
        for lo, hi in self.interm_block_z_bounds_mm:
            in_interm |= (z >= lo) & (z <= hi)
        reg = np.where(np.logical_not(in_si), 3, np.where(in_f30, 0, np.where(in_interm, 1, 2))).astype(np.int64)
        if np.ndim(x_mm) == 0 and np.ndim(y_mm) == 0 and np.ndim(z_mm) == 0:
            return int(reg)
        return reg


def _read_raw_geometry_dict(source: str | Path) -> dict[str, Any]:
    p = assert_unsealed_mc8588_path(source)
    if p.suffix.lower() == ".json":
        return json.loads(p.read_text())
    import uproot  # local import to keep non-ROOT tests lightweight

    with uproot.open(p) as f:
        gt = f["geometry"]
        arr = gt.arrays(library="np")
    out: dict[str, Any] = {}
    for k, v in arr.items():
        val = v[0] if len(v) > 0 else v
        if hasattr(val, "tolist"):
            out[k] = val.tolist()
        else:
            out[k] = float(val) if isinstance(val, (np.floating,)) else int(val) if isinstance(val, (np.integer,)) else val
    return out


def _detect_provenance(pixel_z_exp: np.ndarray, scint_z_exp: np.ndarray, requested: str) -> str:
    if requested != "auto":
        if requested not in (PROVENANCE_DBBDB51, PROVENANCE_48A9E3D):
            raise ValueError(f"Unknown provenance {requested!r}")
        return requested
    # On dbbdb51, exported Scint_V[0] (-2995.5) sits upstream of exported Si[0] (-2981.995)!
    # On fixed 48a9e3d, Si[0] (-2991.995) sits upstream of Scint_V[0] (-2979.490).
    if float(scint_z_exp[0]) < float(pixel_z_exp[0]):
        return PROVENANCE_DBBDB51
    return PROVENANCE_48A9E3D


def _build_causal_54_stations(
    scint_z_true: np.ndarray,
    pinpoint_panels: tuple[int, ...] = PINPOINT_SCINT_PANELS,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Causal 54-station builder: pair each Fortune horizontal panel strictly to its preceding
    vertical partner (`0 < z_H - z_V <= 15.0 mm`), and keep the 12 PinpointBlock panels X-only.
    """
    n_panels = len(scint_z_true)
    pin_set = set(pinpoint_panels)
    panel_to_station = np.full(n_panels, -1, dtype=np.int64)
    panel_to_view = np.zeros(n_panels, dtype=np.int64)
    station_z: list[float] = []
    station_has_y: list[bool] = []
    station_to_doublet: list[int] = []

    doublet_idx = 0
    i = 0
    while i < n_panels:
        st_idx = len(station_z)
        if i in pin_set:
            panel_to_station[i] = st_idx
            panel_to_view[i] = 0
            station_z.append(float(scint_z_true[i]))
            station_has_y.append(False)
            station_to_doublet.append(-1)
            i += 1
        else:
            if i + 1 >= n_panels:
                raise RuntimeError(f"Unpaired Fortune vertical panel at index {i}")
            dz = float(scint_z_true[i + 1] - scint_z_true[i])
            if not (0.0 < dz <= 15.0):
                raise RuntimeError(
                    f"Causal Fortune stereo pairing failed for panels ({i}, {i+1}): dz={dz:.3f} mm"
                )
            panel_to_station[i] = st_idx
            panel_to_view[i] = 0
            panel_to_station[i + 1] = st_idx
            panel_to_view[i + 1] = 1
            station_z.append(0.5 * float(scint_z_true[i] + scint_z_true[i + 1]))
            station_has_y.append(True)
            station_to_doublet.append(doublet_idx)
            doublet_idx += 1
            i += 2

    panel_to_station_view = np.stack([panel_to_station, panel_to_view], axis=1)
    return (
        np.asarray(station_z, dtype=np.float64),
        np.asarray(station_has_y, dtype=bool),
        panel_to_station,
        panel_to_view,
        panel_to_station_view,
        np.asarray(station_to_doublet, dtype=np.int64),
    )


def _build_piecewise_x0(
    tungsten_z_mm: np.ndarray,
    w_thick_mm: float,
    scint_z_mm: np.ndarray,
    scint_thick_mm: float,
    pixel_z_mm: np.ndarray,
    si_thick_mm: float,
) -> tuple[np.ndarray, np.ndarray]:
    """Build monotonic piecewise-linear cumulative X0(z) from physical slab thicknesses."""
    slabs: list[tuple[float, float, float]] = []  # (z_lo, z_hi, 1/X0_mm)
    for zc in tungsten_z_mm:
        slabs.append((float(zc - 0.5 * w_thick_mm), float(zc + 0.5 * w_thick_mm), 1.0 / X0_W_MM))
    for zc in scint_z_mm:
        slabs.append((float(zc - 0.5 * scint_thick_mm), float(zc + 0.5 * scint_thick_mm), 1.0 / X0_SCINT_MM))
    for k in range(min(12, len(pixel_z_mm))):
        zc = float(pixel_z_mm[k])
        slabs.append((zc - 0.5 * si_thick_mm, zc + 0.5 * si_thick_mm, 1.0 / X0_SI_MM))
        # AlWall_Back (2mm), AlCoolingPlate (5mm), AlWall_Front (2mm) inside each PinpointBlock
        slabs.append((zc - 8.005, zc - 6.005, 1.0 / X0_AL_MM))
        slabs.append((zc + 0.005, zc + 5.005, 1.0 / X0_AL_MM))
        slabs.append((zc + 20.005, zc + 22.005, 1.0 / X0_AL_MM))

    edges = sorted({z for lo, hi, _ in slabs for z in (lo, hi)} | {-3005.0, -1650.0})
    knots_z = np.asarray(edges, dtype=np.float64)
    knots_x0 = np.zeros_like(knots_z)
    for idx in range(len(knots_z) - 1):
        z0, z1 = knots_z[idx], knots_z[idx + 1]
        zmid = 0.5 * (z0 + z1)
        inv_x0 = 1.0 / X0_AIR_MM
        for lo, hi, rate in slabs:
            if lo <= zmid <= hi:
                inv_x0 = max(inv_x0, rate)
        knots_x0[idx + 1] = knots_x0[idx] + (z1 - z0) * inv_x0
    return knots_z, knots_x0


def load_geometry_p0(
    source: str | Path | None = None,
    *,
    provenance: str = "auto",
) -> Gen5GeometryP0:
    """Load P0-remediated PINPOINT geometry contract from JSON or unsealed ROOT file."""
    src = Path(source) if source is not None else (
        DEFAULT_GEOMETRY_JSON if DEFAULT_GEOMETRY_JSON.is_file() else DEFAULT_GEOMETRY_ROOT
    )
    g = _read_raw_geometry_dict(src)

    pixel_z_exp = np.asarray(g["pixel_Zpos"], dtype=np.float64)
    scint_z_exp = np.asarray(g["scint_Zpos"], dtype=np.float64)
    tungsten_z_exp = np.asarray(g["tungsten_Zpos"], dtype=np.float64)
    prov = _detect_provenance(pixel_z_exp, scint_z_exp, provenance)

    pixel_z_true = pixel_z_exp.copy()
    scint_z_true = scint_z_exp.copy()
    tungsten_z_true = tungsten_z_exp.copy()

    if prov == PROVENANCE_DBBDB51:
        pixel_z_true[:12] += DBBDB51_SI_Z_SHIFT_MM
        for p in PINPOINT_SCINT_PANELS:
            scint_z_true[p] += DBBDB51_SCINT_V_Z_SHIFT_MM
        for w_idx in PINPOINT_W_BACK_INDICES:
            tungsten_z_true[w_idx] += DBBDB51_W_BACK_Z_SHIFT_MM

    (
        station_z_mm,
        station_has_y,
        panel_to_station,
        panel_to_view,
        panel_to_station_view,
        station_to_doublet,
    ) = _build_causal_54_stations(scint_z_true)

    assert len(station_z_mm) == 54, f"Expected 54 stations, got {len(station_z_mm)}"
    assert int(np.sum(station_has_y)) == 42, f"Expected 42 XY doublets, got {int(np.sum(station_has_y))}"

    w_thick_mm = float(g.get("tungsten_thickness", 5.0))
    scint_thick_mm = float(g.get("scint_thickness", 5.0))
    si_thick_mm = float(g.get("silicon_thickness", 0.010))

    knots_z, knots_x0 = _build_piecewise_x0(
        tungsten_z_true, w_thick_mm, scint_z_true, scint_thick_mm, pixel_z_true, si_thick_mm
    )
    pixel_x0 = np.interp(pixel_z_true, knots_z, knots_x0)
    station_x0 = np.interp(station_z_mm, knots_z, knots_x0)

    # Exact transverse bounds matching Pinpoint_G4 DetectorConstruction.cc
    det_w = float(g.get("detector_width", 266.0))
    det_h = float(g.get("detector_height", 196.0))
    nx = int(g.get("nPixelsX", 12788))
    ny = int(g.get("nPixelsY", 8596))
    dx_mm = det_w / nx
    dy_mm = det_h / ny
    x_pix_center = 0.0
    y_pix_center = -12.0
    px_min, px_max = x_pix_center - 0.5 * det_w, x_pix_center + 0.5 * det_w
    py_min, py_max = y_pix_center - 0.5 * det_h, y_pix_center + 0.5 * det_h

    scint_w = float(g.get("scint_detector_width", 420.0))
    scint_h = float(g.get("scint_detector_height", 420.0))
    n_bars = 40
    bar_pitch_mm = scint_w / n_bars  # 10.5 mm
    bar_width_mm = float(g.get("scint_bar_width", 10.0))
    x_scint_center = 77.0
    y_scint_center = -12.0
    scint_x_min, scint_x_max = x_scint_center - 0.5 * scint_w, x_scint_center + 0.5 * scint_w
    scint_y_min, scint_y_max = y_scint_center - 0.5 * scint_h, y_scint_center + 0.5 * scint_h
    bar_x_centers_mm = scint_x_min + (np.arange(n_bars, dtype=np.float64) + 0.5) * bar_pitch_mm
    bar_y_centers_mm = scint_y_min + (np.arange(n_bars, dtype=np.float64) + 0.5) * bar_pitch_mm

    interm_bounds = np.asarray(
        [[float(pixel_z_true[k] - 8.005), float(pixel_z_true[k] + 22.005)] for k in range(6, 12)],
        dtype=np.float64,
    )
    pinpoint_scint_stations = np.asarray([panel_to_station[p] for p in PINPOINT_SCINT_PANELS], dtype=np.int64)

    return Gen5GeometryP0(
        provenance=prov,
        raw_geometry=g,
        nx=nx,
        ny=ny,
        n_planes=len(pixel_z_true),
        n_target_planes=12,
        n_ipt_planes=len(pixel_z_true) - 12,
        dx_mm=dx_mm,
        dy_mm=dy_mm,
        px_min=px_min,
        px_max=px_max,
        py_min=py_min,
        py_max=py_max,
        x_pix_center=x_pix_center,
        y_pix_center=y_pix_center,
        pixel_z_mm=pixel_z_true,
        pixel_z_exported_mm=pixel_z_exp,
        pixel_x0=pixel_x0,
        n_bars=n_bars,
        bar_pitch_mm=bar_pitch_mm,
        bar_width_mm=bar_width_mm,
        x_scint_center=x_scint_center,
        y_scint_center=y_scint_center,
        scint_x_min=scint_x_min,
        scint_x_max=scint_x_max,
        scint_y_min=scint_y_min,
        scint_y_max=scint_y_max,
        bar_x_centers_mm=bar_x_centers_mm,
        bar_y_centers_mm=bar_y_centers_mm,
        scint_panel_z_mm=scint_z_true,
        scint_panel_z_exported_mm=scint_z_exp,
        n_stations=len(station_z_mm),
        n_doublets=int(np.sum(station_has_y)),
        station_z_mm=station_z_mm,
        station_x0=station_x0,
        station_has_y=station_has_y,
        panel_to_station=panel_to_station,
        panel_to_view=panel_to_view,
        panel_to_station_view=panel_to_station_view,
        station_to_doublet=station_to_doublet,
        pinpoint_scint_stations=pinpoint_scint_stations,
        w_x_min_mm=-133.0,
        w_x_max_mm=297.0,
        w_y_min_mm=-222.0,
        w_y_max_mm=208.0,
        w_thickness_mm=w_thick_mm,
        tungsten_z_mm=tungsten_z_true,
        tungsten_z_exported_mm=tungsten_z_exp,
        x0_knots_z=knots_z,
        x0_knots_val=knots_x0,
        total_x0=float(knots_x0[-1]),
        front30_z_bounds_mm=(-3000.0, -2819.94),
        interm_block_z_bounds_mm=interm_bounds,
    )
