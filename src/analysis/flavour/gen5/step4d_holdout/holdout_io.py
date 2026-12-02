"""Stage 337 (Step 4D) Zero-Frozen-Edit `Dev-Holdout (r == 15)` IO & Two-Key Interlock.

Provides strictly isolated, zero-frozen-edit access to authorized `Dev-Holdout (r == 15)` CSR shards
without modifying any frozen Stage 331-336 file (`FROZEN_DIFF_BYTES == 0` vs `c737903`).

Safety & Blinding Guarantees:
  - Enforces the mandatory Two-Key Anti-Accident Interlock (`--i-confirm-human-holdout-authorization`
    + live `verify_freeze_manifest_integrity(check_checkpoint_files=True)` matching `ab44f17b...`).
  - Hard-asserts `chunk_id % 20 == expected_r_mod20` and `r_mod20 == expected_r_mod20` on 100% of
    loaded events (`SealViolationError` otherwise).
  - Permanently blocks `Cal-A (r=16,17)`, `Cut-B (r=18,19)`, `Confirm (shards/100..149)`,
    `sealed_truth_meta/`, `MC 10081-10084`, and `v6_clean_v3` (`seal_violations == 0`).
  - Inherits 100% of frozen `FastCSRShard` batch collation, 3-channel DAMPE flank computation,
    and `include_truth=False` zero-truth-leak enforcement.
"""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
import fcntl
import hashlib
import json
import os
from pathlib import Path
import shutil
from typing import Any
import zipfile

import numpy as np

from analysis.flavour.gen5.fast_csr_loader import (
    FastCSRShard,
    default_mmap_cache_root,
)
from analysis.flavour.gen5.geometry_p0 import Gen5GeometryP0, load_geometry_p0
from analysis.flavour.gen5.phase3.rn_la_and_stage2 import (
    _precompute_shard_aux_features,
    _precompute_shard_pv_anchors,
)
from analysis.flavour.gen5.phase5.nsbi_phase5_closure import (
    verify_freeze_manifest_integrity,
)
from analysis.flavour.gen5.seal_and_splits import (
    GEN5_CACHE_ROOT,
    GEN5_RESULTS_ROOT,
    SealViolationError,
    assert_unsealed_mc8588_path,
)

STAGE336_FREEZE_MANIFEST_PATH = (
    GEN5_RESULTS_ROOT / "phase5" / "phase5_pre_holdout_freeze_manifest.json"
)
EXPECTED_STAGE336_MANIFEST_SHA256 = (
    "ab44f17b4286cc7ed2d4a3d98bb850880c968acb0711e473b29f591dbe1ed204"
)
DEV_VAL_EXPECTED_UNIFIED_G_CAL_HASH = (
    "040429f1a4405c2e7e2b690c46ee833d174e6b8fd4cfbb0e9f67a00782d440b3"
)
STEP4D_RESULTS_ROOT = GEN5_RESULTS_ROOT / "step4d_holdout_r15"
DEV_HOLDOUT_INDEX_PATH = GEN5_CACHE_ROOT / "dev_holdout_index.parquet"
DEV_HOLDOUT_CSR_PATH = GEN5_CACHE_ROOT / "dev_holdout_csr.npz"


def enforce_step4d_two_key_interlock(
    *,
    human_authorized: bool,
    manifest_path: str | Path = STAGE336_FREEZE_MANIFEST_PATH,
    expected_manifest_sha256: str = EXPECTED_STAGE336_MANIFEST_SHA256,
    check_checkpoint_files: bool = True,
) -> tuple[dict[str, Any], dict[str, Any]]:
    """Enforce mandatory Two-Key Anti-Accident Interlock BEFORE touching any `r == 15` file.

    Key 1: Explicit `human_authorized=True` (`--i-confirm-human-holdout-authorization`).
    Key 2: Live cryptographic `verify_freeze_manifest_integrity(..., check_checkpoint_files=True)`
           AND exact `manifest_content_sha256 == expected_manifest_sha256`.

    Raises:
        PermissionError: if `human_authorized` is False.
        ValueError / KeyError / FileNotFoundError / SealViolationError: if manifest fails integrity check.
    """
    if not bool(human_authorized):
        raise PermissionError(
            "Step 4D Dev-Holdout (r == 15) access denied: explicit human authorization flag "
            "`--i-confirm-human-holdout-authorization` is mandatory."
        )

    mpath = Path(manifest_path)
    ver = verify_freeze_manifest_integrity(
        mpath,
        check_checkpoint_files=bool(check_checkpoint_files),
    )
    if not bool(ver.get("passed", False)):
        raise ValueError(f"Freeze manifest integrity check did not pass: {ver}")

    manifest = json.loads(mpath.read_text(encoding="utf-8"))
    actual_sha = str(manifest.get("manifest_content_sha256", ""))
    if expected_manifest_sha256 and actual_sha != str(expected_manifest_sha256):
        raise ValueError(
            f"Parent Stage 336 manifest_content_sha256 mismatch: "
            f"expected {expected_manifest_sha256}, got {actual_sha}"
        )
    return manifest, ver


def unpack_holdout_npz_to_mmap_dir(
    npz_path: str | Path,
    *,
    mmap_root: Path | None = None,
    workers: int = 8,
    keys: tuple[str, ...] | None = None,
    allow_untouched_holdout: bool = True,
) -> Path:
    """Extract a Gen5 CSR `.npz` shard in parallel into a local SSD mmap directory.

    Mirrors frozen `fast_csr_loader._unpack_npz_to_mmap_dir` with `flock` atomic locking while
    explicitly supporting authorized `allow_untouched_holdout=True` (and still unconditionally
    blocking `Cal-A / Cut-B / Confirm / sealed_truth_meta / MC 10081-10084 / v6_clean_v3`).
    """
    p = assert_unsealed_mc8588_path(
        Path(npz_path),
        allow_untouched_holdout=bool(allow_untouched_holdout),
    )
    st = p.stat()
    sig = hashlib.sha256(
        f"{p.resolve()}|{st.st_size}|{st.st_mtime_ns}".encode("utf-8")
    ).hexdigest()[:12]
    root = default_mmap_cache_root() if mmap_root is None else Path(mmap_root)
    target_dir = root / f"{p.stem}_{sig}"
    target_dir.mkdir(parents=True, exist_ok=True)
    ready_file = target_dir / ".READY"
    lock_file = target_dir / ".LOCK"

    if ready_file.is_file():
        return target_dir

    with lock_file.open("w") as lf:
        fcntl.flock(lf.fileno(), fcntl.LOCK_EX)
        try:
            if ready_file.is_file():
                return target_dir

            with zipfile.ZipFile(p, "r") as zf:
                members = [
                    info.filename
                    for info in zf.infolist()
                    if info.filename.endswith(".npy")
                ]
            if keys is not None:
                want = {f"{k}.npy" for k in keys}
                members = [m for m in members if m in want]

            def _extract_one(member: str) -> str:
                dst = target_dir / member
                if dst.is_file():
                    return member
                tmp = target_dir / f".{member}.tmp.{os.getpid()}"
                with zipfile.ZipFile(p, "r") as zf_loc:
                    with zf_loc.open(member, "r") as src, tmp.open("wb") as out:
                        shutil.copyfileobj(src, out, length=4 * 1024 * 1024)
                tmp.replace(dst)
                return member

            n_w = max(1, min(int(workers), len(members), os.cpu_count() or 4))
            if n_w == 1:
                for m in members:
                    _extract_one(m)
            else:
                with ThreadPoolExecutor(max_workers=n_w) as pool:
                    list(pool.map(_extract_one, members))

            if keys is None:
                meta = {
                    "source": str(p),
                    "size_bytes": int(st.st_size),
                    "n_arrays": len(members),
                    "arrays": sorted(m[:-4] for m in members),
                }
                (target_dir / "meta.json").write_text(json.dumps(meta, indent=2) + "\n")
                ready_file.write_text("ok\n")
        finally:
            fcntl.flock(lf.fileno(), fcntl.LOCK_UN)
    return target_dir


class HoldoutFastCSRShard(FastCSRShard):
    """Zero-frozen-edit `FastCSRShard` subclass with strict `chunk_id % 20 == expected_r_mod20` lock.

    Overrides `__init__` ONLY (does not call `super().__init__` so frozen `_resolve_shard_path` and
    `_unpack_npz_to_mmap_dir` remain 100% untouched) and inherits 100% of `FastCSRShard`'s batch
    collation, vectorized 3-channel DAMPE flank calculation, and `include_truth=False` isolation.
    """

    def __init__(
        self,
        npz_path: str | Path,
        *,
        mmap_root: Path | None = None,
        workers: int = 8,
        mmap_mode: str | None = "r",
        geom: Gen5GeometryP0 | None = None,
        force_recompute_flanks: bool = False,
        expected_r_mod20: int = 15,
    ) -> None:
        exp_r = int(expected_r_mod20)
        if exp_r < 0 or exp_r >= 16:
            raise SealViolationError(
                f"Forbidden expected_r_mod20={exp_r}: sealed moduli r >= 16 are permanently blocked!"
            )
        allow_ho = exp_r == 15
        self.expected_r_mod20 = exp_r
        self.npz_path = assert_unsealed_mc8588_path(
            Path(npz_path),
            allow_untouched_holdout=allow_ho,
        )
        self.geom = load_geometry_p0() if geom is None else geom
        self.force_recompute_flanks = bool(force_recompute_flanks)
        self.mmap_dir = unpack_holdout_npz_to_mmap_dir(
            self.npz_path,
            mmap_root=mmap_root,
            workers=workers,
            allow_untouched_holdout=allow_ho,
        )
        self._arrays: dict[str, np.ndarray] = {}
        for p in sorted(self.mmap_dir.glob("*.npy")):
            key = p.stem
            self._arrays[key] = np.load(p, mmap_mode=mmap_mode, allow_pickle=False)

        if "pix_indptr" not in self._arrays:
            raise ValueError(f"CSR shard missing required array 'pix_indptr': {self.npz_path}")
        if "chunk_id" not in self._arrays or "r_mod20" not in self._arrays:
            raise SealViolationError(
                f"Shard {self.npz_path} missing required chunk_id/r_mod20 blinding columns!"
            )

        self.n_events = int(len(self._arrays["pix_indptr"]) - 1)
        self.has_stored_flanks = (
            "bar_flank_near_pe" in self._arrays
            and "bar_flank_far_pe" in self._arrays
            and "bar_flank_long_pe" in self._arrays
        )

        # HARD CHUNK-MODULUS ASSERTION: 100% of events must strictly match expected_r_mod20
        cids = np.asarray(self._arrays["chunk_id"][:], dtype=np.int64)
        rmod = np.asarray(self._arrays["r_mod20"][:], dtype=np.int64)
        if cids.size != self.n_events or rmod.size != self.n_events or self.n_events <= 0:
            raise SealViolationError(
                f"Shard {self.npz_path} has inconsistent or empty chunk_id/r_mod20 length "
                f"(n_events={self.n_events}, chunk_id={cids.size}, r_mod20={rmod.size})."
            )
        obs_mod = cids % 20
        if np.any(obs_mod >= 16) or np.any(rmod >= 16):
            raise SealViolationError(
                f"Shard {self.npz_path} contains permanently sealed chunk modulus >= 16: "
                f"chunk_id%20={np.unique(obs_mod).tolist()}, r_mod20={np.unique(rmod).tolist()}"
            )
        if not (np.all(obs_mod == exp_r) and np.all(rmod == exp_r)):
            raise SealViolationError(
                f"Shard {self.npz_path} violated r_mod20=={exp_r} invariant! "
                f"Observed unique chunk_id%20={np.unique(obs_mod).tolist()}, "
                f"r_mod20={np.unique(rmod).tolist()}"
            )


def load_holdout_shard_context(
    npz_path: str | Path = DEV_HOLDOUT_CSR_PATH,
    *,
    mmap_root: Path | None = None,
    workers: int = 8,
    expected_r_mod20: int = 15,
    geom: Gen5GeometryP0 | None = None,
) -> dict[str, Any]:
    """Load an authorized Step 4D CSR shard (`expected_r_mod20=15`, or `11` for `T3` Dev-Val smoke)
    plus exact PV anchor & auxiliary tables compatible with frozen `Phase3CSRLoader`.
    """
    shard = HoldoutFastCSRShard(
        npz_path,
        mmap_root=mmap_root,
        workers=workers,
        geom=geom,
        expected_r_mod20=expected_r_mod20,
    )
    geom_use = shard.geom
    v_anchor_mm, has_si_obs = _precompute_shard_pv_anchors(shard, geom_use)
    spec_feat, global_feat = _precompute_shard_aux_features(shard)
    return {
        "path": shard.npz_path,
        "shard": shard,
        "v_anchor_mm": v_anchor_mm,
        "has_si_obs": has_si_obs,
        "spec_feat": spec_feat,
        "global_feat": global_feat,
        "geom": geom_use,
    }


__all__ = [
    "STAGE336_FREEZE_MANIFEST_PATH",
    "EXPECTED_STAGE336_MANIFEST_SHA256",
    "DEV_VAL_EXPECTED_UNIFIED_G_CAL_HASH",
    "STEP4D_RESULTS_ROOT",
    "DEV_HOLDOUT_INDEX_PATH",
    "DEV_HOLDOUT_CSR_PATH",
    "enforce_step4d_two_key_interlock",
    "unpack_holdout_npz_to_mmap_dir",
    "HoldoutFastCSRShard",
    "load_holdout_shard_context",
]
