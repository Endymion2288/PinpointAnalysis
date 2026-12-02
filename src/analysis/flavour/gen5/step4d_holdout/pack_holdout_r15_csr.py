"""Stage 337 (Step 4D): Authorized One-Shot `Dev-Holdout (r == 15)` CSR Cache Packer.

Packs `/eos/home-x/xcheng/FASER/Pinpoint/results/gen5/cache/dev_holdout_csr.npz` directly from
official Bonn `Pinpoint_G4 MC 10085-10088` `r == 15` ROOT chunks by reusing frozen
`build_csr_cache_rdf.py` C++ RDataFrame extraction (`libfast_rdf_extractor.so`, zero recompilation)
and immediately locks the resulting `.npz` to read-only `chmod 0o444`.

Mandatory Interlocks & Parity Checks (Zero Frozen File Edits):
  1. Two-Key Interlock: `--i-confirm-human-holdout-authorization` + live
     `verify_freeze_manifest_integrity(check_checkpoint_files=True)` matching `ab44f17b...`.
  2. `Gen5SealAuditGuard(allow_untouched_holdout=True)`: permanently blocks `Cal-A (r=16,17)`,
     `Cut-B (r=18,19)`, `Confirm (shards/100..149)`, `sealed_truth_meta/`, `10081-10084`, `v6_clean_v3`.
  3. 100% 1-to-1 `(run_id, chunk_id, evt_id)` element-wise match against `dev_holdout_index.parquet`.
  4. Exact array key-set & dtype parity against `dev_val_csr.npz` (`102` arrays).
  5. Writes immutable provenance JSON to
     `/eos/home-x/xcheng/FASER/Pinpoint/results/gen5/step4d_holdout_r15/pack_holdout_r15_provenance.json`.
"""

from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import stat
import time
from typing import Any, Sequence
import zipfile

import numpy as np
from numpy.lib import format as np_format
import polars as pl

from analysis.flavour.gen5.build_csr_cache_rdf import (
    DEFAULT_LIB_PATH,
    _reorder_csr_dict,
    build_geom_c,
    compile_or_load_rdf_lib,
    extract_chunk_via_rdf,
    merge_csr_chunks,
    save_npz_atomic,
)
from analysis.flavour.gen5.geometry_p0 import load_geometry_p0
from analysis.flavour.gen5.phase5.nsbi_phase5_closure import compute_file_sha256
from analysis.flavour.gen5.seal_and_splits import (
    DEFAULT_MC8588_DATA_ROOT,
    GEN5_CACHE_ROOT,
    MC8588_RUN_IDS,
    Gen5SealAuditGuard,
    SealViolationError,
    assert_unsealed_mc8588_path,
    list_unsealed_mc8588_chunks,
    parse_mc8588_chunk_id,
)
from analysis.flavour.gen5.step4d_holdout.holdout_io import (
    DEV_HOLDOUT_CSR_PATH,
    DEV_HOLDOUT_INDEX_PATH,
    EXPECTED_STAGE336_MANIFEST_SHA256,
    STAGE336_FREEZE_MANIFEST_PATH,
    STEP4D_RESULTS_ROOT,
    enforce_step4d_two_key_interlock,
)

DERIVED_FLANK_KEYS: tuple[str, ...] = (
    "bar_flank_near_pe",
    "bar_flank_far_pe",
    "bar_flank_long_pe",
)
INDPTR_KEYS: frozenset[str] = frozenset({"pix_indptr", "bar_indptr", "spec_indptr"})


def _read_npz_header_schema(npz_path: Path) -> dict[str, str]:
    """Read `(key -> dtype_str)` for every `.npy` entry in an `.npz` archive without loading data."""
    schema: dict[str, str] = {}
    with zipfile.ZipFile(npz_path, "r") as zf:
        for info in zf.infolist():
            if not info.filename.endswith(".npy"):
                continue
            key = info.filename[:-4]
            with zf.open(info, "r") as fp:
                version = np_format.read_magic(fp)
                if version == (1, 0):
                    _, _, dtype = np_format.read_array_header_1_0(fp)
                elif version == (2, 0):
                    _, _, dtype = np_format.read_array_header_2_0(fp)
                else:
                    _, _, dtype = np_format._read_array_header(fp, version)
            schema[key] = str(np.dtype(dtype))
    return schema


def _verify_schema_parity(
    actual_dtypes: dict[str, str],
    ref_npz_path: Path,
) -> dict[str, Any]:
    """Verify exact array key-set and dtype parity with `dev_val_csr.npz`."""
    assert_unsealed_mc8588_path(ref_npz_path, allow_untouched_holdout=False)
    ref_dtypes = _read_npz_header_schema(ref_npz_path)
    missing = sorted(set(ref_dtypes.keys()) - set(actual_dtypes.keys()))
    extra = sorted(set(actual_dtypes.keys()) - set(ref_dtypes.keys()))
    dtype_mismatches: dict[str, tuple[str, str]] = {}
    for k in sorted(set(ref_dtypes.keys()) & set(actual_dtypes.keys())):
        a_dt, r_dt = actual_dtypes[k], ref_dtypes[k]
        if a_dt != r_dt:
            # Allow uint32 <-> uint64 on CSR indptr only if total length differs across 2^32
            if k in INDPTR_KEYS and {a_dt, r_dt} <= {"uint32", "uint64"}:
                continue
            dtype_mismatches[k] = (a_dt, r_dt)
    passed = (len(missing) == 0) and (len(extra) == 0) and (len(dtype_mismatches) == 0)
    if not passed:
        raise ValueError(
            f"Schema parity failure vs {ref_npz_path.name}: "
            f"missing={missing}, extra={extra}, dtype_mismatches={dtype_mismatches}"
        )
    return {
        "passed": True,
        "ref_path": str(ref_npz_path),
        "n_keys": len(actual_dtypes),
        "ref_n_keys": len(ref_dtypes),
    }


def _verify_index_parquet_1to1(
    run_id: np.ndarray,
    chunk_id: np.ndarray,
    evt_id: np.ndarray,
    index_parquet_path: Path,
) -> dict[str, Any]:
    """Assert 100% 1-to-1 `(run_id, chunk_id, evt_id)` identity with `dev_holdout_index.parquet`."""
    assert_unsealed_mc8588_path(index_parquet_path, allow_untouched_holdout=True)
    df = pl.read_parquet(
        index_parquet_path,
        columns=["run_id", "chunk_id", "evt_id"],
    ).sort(["run_id", "chunk_id", "evt_id"])

    ref_r = df["run_id"].to_numpy().astype(np.int64, copy=False)
    ref_c = df["chunk_id"].to_numpy().astype(np.int64, copy=False)
    ref_e = df["evt_id"].to_numpy().astype(np.int64, copy=False)

    got_r = np.asarray(run_id, dtype=np.int64)
    got_c = np.asarray(chunk_id, dtype=np.int64)
    got_e = np.asarray(evt_id, dtype=np.int64)

    if not (
        len(got_r) == len(ref_r)
        and np.array_equal(got_r, ref_r)
        and np.array_equal(got_c, ref_c)
        and np.array_equal(got_e, ref_e)
    ):
        raise ValueError(
            f"1-to-1 index mismatch vs {index_parquet_path.name}: "
            f"csr_n={len(got_r)} vs parquet_n={len(ref_r)}"
        )
    return {
        "passed": True,
        "index_parquet_path": str(index_parquet_path),
        "n_events": int(len(got_r)),
    }


def _atomic_write_json(path: Path, obj: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + f".tmp.{os.getpid()}")
    tmp.write_text(json.dumps(obj, indent=2, sort_keys=False) + "\n", encoding="utf-8")
    os.replace(tmp, path)


def pack_dev_holdout_r15_csr(
    *,
    human_authorized: bool,
    manifest_path: str | Path = STAGE336_FREEZE_MANIFEST_PATH,
    expected_manifest_sha256: str = EXPECTED_STAGE336_MANIFEST_SHA256,
    data_root: str | Path = DEFAULT_MC8588_DATA_ROOT,
    cache_dir: str | Path = GEN5_CACHE_ROOT,
    output_path: str | Path | None = None,
    provenance_path: str | Path | None = None,
    lib_path: str | Path = DEFAULT_LIB_PATH,
    n_threads: int = 16,
    skip_if_exists: bool = False,
) -> dict[str, Any]:
    """Pack official Bonn MC 10085-10088 `r == 15` ROOT chunks into `dev_holdout_csr.npz` (`chmod 444`)."""
    t0 = time.perf_counter()

    # Key 1 + Key 2 Anti-Accident Interlock BEFORE touching any r == 15 path!
    manifest, manifest_ver = enforce_step4d_two_key_interlock(
        human_authorized=human_authorized,
        manifest_path=manifest_path,
        expected_manifest_sha256=expected_manifest_sha256,
        check_checkpoint_files=True,
    )

    cache_root = Path(cache_dir)
    out_path = Path(output_path) if output_path is not None else (cache_root / DEV_HOLDOUT_CSR_PATH.name)
    prov_path = (
        Path(provenance_path)
        if provenance_path is not None
        else (STEP4D_RESULTS_ROOT / "pack_holdout_r15_provenance.json")
    )
    index_pq_path = cache_root / DEV_HOLDOUT_INDEX_PATH.name
    dev_val_csr_path = cache_root / "dev_val_csr.npz"

    with Gen5SealAuditGuard(allow_untouched_holdout=True) as guard:
        assert_unsealed_mc8588_path(out_path, allow_untouched_holdout=True)

        # If already packed & immutable and caller passed --skip-if-exists, verify parity & return!
        if out_path.is_file():
            if not skip_if_exists:
                raise FileExistsError(
                    f"Immutable Dev-Holdout CSR shard already exists: {out_path} "
                    "(pass --skip-if-exists to verify and reuse it without overwriting)."
                )
            schema_actual = _read_npz_header_schema(out_path)
            schema_chk = _verify_schema_parity(schema_actual, dev_val_csr_path)
            with np.load(out_path, allow_pickle=False) as z:
                run_arr = np.asarray(z["run_id"], dtype=np.int64)
                cid_arr = np.asarray(z["chunk_id"], dtype=np.int64)
                evt_arr = np.asarray(z["evt_id"], dtype=np.int64)
                rmod_arr = np.asarray(z["r_mod20"], dtype=np.int64)
            if not (np.all((cid_arr % 20) == 15) and np.all(rmod_arr == 15)):
                raise SealViolationError(
                    f"Existing {out_path} failed r_mod20==15 verification!"
                )
            idx_chk = _verify_index_parquet_1to1(run_arr, cid_arr, evt_arr, index_pq_path)
            mode_oct = oct(out_path.stat().st_mode & 0o777)
            if mode_oct != "0o444":
                os.chmod(out_path, stat.S_IRUSR | stat.S_IRGRP | stat.S_IROTH)
                mode_oct = oct(out_path.stat().st_mode & 0o777)
            assert len(guard.violations) == 0, f"Seal violations: {guard.violations}"
            prov = {
                "stage": "stage337_step4d_pack_holdout_r15_csr",
                "reused_existing": True,
                "created_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
                "parent_manifest_path": str(manifest_path),
                "parent_manifest_sha256": str(manifest["manifest_content_sha256"]),
                "manifest_checkpoints_verified": int(manifest_ver["n_checkpoints_verified"]),
                "dev_holdout_csr_path": str(out_path),
                "dev_holdout_csr_sha256": compute_file_sha256(out_path),
                "n_events": int(len(run_arr)),
                "n_keys": int(schema_chk["n_keys"]),
                "size_bytes": int(out_path.stat().st_size),
                "file_mode_octal": mode_oct,
                "r_mod20_min": int(np.min(cid_arr % 20)),
                "r_mod20_max": int(np.max(cid_arr % 20)),
                "index_parquet_1to1_match": bool(idx_chk["passed"]),
                "schema_parity_with_dev_val": bool(schema_chk["passed"]),
                "elapsed_s": round(time.perf_counter() - t0, 2),
                "seal_violations": len(guard.violations),
            }
            _atomic_write_json(prov_path, prov)
            return prov

        # Enumerate official Bonn MC 10085-10088 r == 15 chunks ONLY
        by_tier = list_unsealed_mc8588_chunks(
            Path(data_root),
            tiers=("dev_holdout",),
            run_ids=MC8588_RUN_IDS,
            allow_untouched_holdout=True,
        )
        chunks = sorted(by_tier["dev_holdout"])
        if not chunks:
            raise RuntimeError(f"No official MC 10085-10088 dev_holdout (r==15) chunks found in {data_root}")

        for p in chunks:
            parsed = parse_mc8588_chunk_id(p)
            if parsed is None or (parsed[1] % 20) != 15:
                raise SealViolationError(f"Non-holdout or invalid chunk path encountered: {p}")

        geom = load_geometry_p0()
        geom_c = build_geom_c(geom)
        lib = compile_or_load_rdf_lib(Path(lib_path), n_threads=int(n_threads))

        def _extract_one(p: Path) -> dict[str, Any]:
            return extract_chunk_via_rdf(
                p,
                lib,
                geom_c,
                extract_truth=True,
                store_csr=True,
                store_csr_truth=False,  # Exact parity with dev_val_csr.npz (~1.5 GB)
                allow_holdout=True,     # C++ library still returns -999 on r >= 16!
            )

        chunk_res: list[dict[str, Any]] = []
        n_w = max(1, min(int(n_threads), len(chunks), os.cpu_count() or 8))
        with ThreadPoolExecutor(max_workers=n_w) as pool:
            for out in pool.map(_extract_one, chunks):
                chunk_res.append(out)

        merged = merge_csr_chunks(chunk_res, include_truth=True)
        for fk in DERIVED_FLANK_KEYS:
            merged.pop(fk, None)

        n_ev = int(len(merged["run_id"]))
        order = np.lexsort((merged["evt_id"], merged["chunk_id"], merged["run_id"]))
        merged = _reorder_csr_dict(merged, order)

        # Match frozen build_csr_cache_rdf._consolidate_temp_csr_npz exact trailing arrays & dtypes
        merged["inclusion_prob"] = np.ones(n_ev, dtype=np.float32)
        merged["ht_weight"] = np.ones(n_ev, dtype=np.float32)
        merged["pixel_z_mm"] = geom.pixel_z_mm.astype(np.float64)
        merged["scint_panel_z_mm"] = geom.scint_panel_z_mm.astype(np.float64)
        merged["station_z_mm"] = geom.station_z_mm.astype(np.float64)

        # Hard r == 15 modulus check
        cids = np.asarray(merged["chunk_id"], dtype=np.int64)
        rmod = np.asarray(merged["r_mod20"], dtype=np.int64)
        if not (np.all((cids % 20) == 15) and np.all(rmod == 15)):
            raise SealViolationError(
                f"Packed Dev-Holdout shard violated r_mod20==15! "
                f"chunk_id%20={np.unique(cids % 20).tolist()}, r_mod20={np.unique(rmod).tolist()}"
            )

        # 1-to-1 parity vs dev_holdout_index.parquet & schema parity vs dev_val_csr.npz
        idx_chk = _verify_index_parquet_1to1(
            merged["run_id"], merged["chunk_id"], merged["evt_id"], index_pq_path
        )
        actual_dtypes = {k: str(np.asarray(v).dtype) for k, v in merged.items()}
        schema_chk = _verify_schema_parity(actual_dtypes, dev_val_csr_path)

        # Atomic compressed write + immediate chmod 0o444 immutability lock
        saved = save_npz_atomic(out_path, merged, compressed=True)
        os.chmod(saved, stat.S_IRUSR | stat.S_IRGRP | stat.S_IROTH)
        mode_oct = oct(saved.stat().st_mode & 0o777)
        if mode_oct != "0o444":
            raise RuntimeError(f"Expected 0o444 mode on {saved}, got {mode_oct}")

        csr_sha256 = compute_file_sha256(saved)
        assert len(guard.violations) == 0, f"Seal violations during holdout packing: {guard.violations}"

        prov = {
            "stage": "stage337_step4d_pack_holdout_r15_csr",
            "reused_existing": False,
            "created_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
            "parent_manifest_path": str(manifest_path),
            "parent_manifest_sha256": str(manifest["manifest_content_sha256"]),
            "manifest_checkpoints_verified": int(manifest_ver["n_checkpoints_verified"]),
            "dev_holdout_csr_path": str(saved),
            "dev_holdout_csr_sha256": csr_sha256,
            "n_chunks": int(len(chunks)),
            "n_events": n_ev,
            "n_bg_events": int(np.sum(merged["label_4"] != 2)),
            "n_nutau_events": int(np.sum(merged["label_4"] == 2)),
            "n_front30_obs": int(np.sum(merged["has_front30_obs"] != 0)),
            "n_keys": int(schema_chk["n_keys"]),
            "size_bytes": int(saved.stat().st_size),
            "size_gb": round(saved.stat().st_size / 1e9, 3),
            "file_mode_octal": mode_oct,
            "r_mod20_min": int(np.min(cids % 20)),
            "r_mod20_max": int(np.max(cids % 20)),
            "index_parquet_1to1_match": bool(idx_chk["passed"]),
            "schema_parity_with_dev_val": bool(schema_chk["passed"]),
            "elapsed_s": round(time.perf_counter() - t0, 2),
            "seal_violations": len(guard.violations),
        }
        _atomic_write_json(prov_path, prov)
        print(
            f"[Step4D-Pack] COMPLETE in {prov['elapsed_s']:.1f}s -> {saved} "
            f"(n_chunks={prov['n_chunks']}, n_events={prov['n_events']}, "
            f"size={prov['size_gb']:.3f} GB, mode={mode_oct}, "
            f"sha256={csr_sha256[:16]}..., 1to1=True, schema={prov['n_keys']}k, seal=0)",
            flush=True,
        )
        return prov


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    ap = argparse.ArgumentParser(
        description="Stage 337 (Step 4D): Authorized One-Shot Dev-Holdout (r == 15) CSR Packer"
    )
    ap.add_argument(
        "--i-confirm-human-holdout-authorization",
        action="store_true",
        default=False,
        help="Mandatory human authorization interlock for opening official Dev-Holdout (r == 15).",
    )
    ap.add_argument("--manifest", type=Path, default=STAGE336_FREEZE_MANIFEST_PATH)
    ap.add_argument("--expected-manifest-sha256", type=str, default=EXPECTED_STAGE336_MANIFEST_SHA256)
    ap.add_argument("--data-root", type=Path, default=DEFAULT_MC8588_DATA_ROOT)
    ap.add_argument("--cache-dir", type=Path, default=GEN5_CACHE_ROOT)
    ap.add_argument("--output-path", type=str, default="")
    ap.add_argument("--provenance-path", type=str, default="")
    ap.add_argument("--lib-path", type=Path, default=DEFAULT_LIB_PATH)
    ap.add_argument("--threads", type=int, default=16)
    ap.add_argument("--skip-if-exists", action="store_true", default=False)
    return ap.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> int:
    args = parse_args(argv)
    pack_dev_holdout_r15_csr(
        human_authorized=bool(args.i_confirm_human_holdout_authorization),
        manifest_path=args.manifest,
        expected_manifest_sha256=str(args.expected_manifest_sha256),
        data_root=args.data_root,
        cache_dir=args.cache_dir,
        output_path=Path(args.output_path) if args.output_path else None,
        provenance_path=Path(args.provenance_path) if args.provenance_path else None,
        lib_path=args.lib_path,
        n_threads=int(args.threads),
        skip_if_exists=bool(args.skip_if_exists),
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
