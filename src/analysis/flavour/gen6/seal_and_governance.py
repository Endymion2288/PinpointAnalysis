"""Gen6 kernel-level blinding guard (`Gen6SealAuditGuard`) and Gate-0 pre-training audit signoff verifier.

Enforces the four-tier Gen6 data governance red lines (`07` §4.2 & `08` §6):
  1. Permanently blocked (ZERO unlock flag exists):
       - `r_mod20 >= 16` (`Cal-A`, `Cut-B`), `Confirm`, `shards/100..149`, `sealed_truth_meta/`,
         deprecated `MC 10081-10084`, `v6_clean_v3`, `l2_ssl_300k`.
  2. Retired / consumed Gen5 holdout (hard-blocked in Gen6):
       - `r_mod20 == 15` (`dev_holdout`, `dev_holdout_csr.npz`, `dev_holdout_index.parquet`).
  3. Clean internal blind holdouts (locked by default):
       - `Gen6-Holdout-Int` (`r_mod20 == 12` excluding 2,000 `is_legacy_tune_screen` events)
         unlockable ONLY with explicit `authorize_gen6_holdout_r12=True` AND a verified
         freeze manifest (`git_sha` + `config_sha256`).
       - `Gen6-Reserve-Holdout` (`r_mod20 == 13` excluding 6,000 `is_legacy_tune6k` events)
         blocked by default.
  4. Pure-SSL zero-truth domain:
       - `Gen6-Pure-SSL` (`r_mod20 == 14`) strictly enforces `truth_columns_count == 0`.

Also provides `Gate0SignoffVerifier` which blocks ANY real training run unless
`pre_train_audit_signoff.json` exists, reports `gate0_open_blockers == 0`, passes all 7
gates (`G1..G7`), and matches the live SHA-256 digest of every audited source file on disk.
"""

from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path
import re
import subprocess
import sys
import threading
from typing import Any, Iterable, Mapping

import numpy as np

from analysis.flavour.gen5.seal_and_splits import (
    parse_mc8588_chunk_id,
)
from analysis.flavour.gen6.config import is_forbidden_truth_key
from analysis.flavour.nextgen.seal_guard import (
    SealAuditGuard,
    SealViolationError,
    assert_unsealed_path,
)

GEN6_RESULTS_ROOT = Path("/eos/home-x/xcheng/FASER/Pinpoint/results/gen6")
GEN6_CACHE_ROOT = GEN6_RESULTS_ROOT / "cache"

GEN6_SPLIT_TIERS: dict[str, frozenset[int]] = {
    "gen6_train": frozenset(range(0, 10)),
    "gen6_screen": frozenset({10}),
    "gen6_val_dev": frozenset({11}),
    "gen6_holdout_int": frozenset({12}),
    "gen6_reserve_holdout": frozenset({13}),
    "gen6_pure_ssl": frozenset({14}),
}
GEN6_RETIRED_MODULI: frozenset[int] = frozenset({15})
GEN6_SEALED_MODULI: frozenset[int] = frozenset({16, 17, 18, 19})

_DEPRECATED_RE = re.compile(r"(?:^|[^0-9])1008[1-4](?:$|[^0-9])|v6_clean_v3|l2_ssl_300k")
_DEPRECATED_TOKEN_RE = re.compile(r"v6_clean_v3|l2_ssl_300k")
_DEPRECATED_RUN_RE = re.compile(r"(?:^|[^0-9])1008[1-4](?:$|[^0-9])")
_NON_ALNUM_SPLIT_RE = re.compile(r"[^0-9a-z]+")
_HEX_DIGEST_TOKEN_RE = re.compile(r"^[0-9a-f]{24,}$")
_SHARD_RMOD_RE = re.compile(r"(?:^|[/\\._=-])r[_=-]?0?(1[2356789])(?:$|[/\\._-])")
_MC8588_ALT_CHUNK_RE = re.compile(r"(?:^|[^0-9])(1008[5-8])[/\\]+0*(\d+)\.root$")
_R15_NAME_RE = re.compile(r"dev_holdout|holdout_r15|r15_holdout")
_R12_NAME_RE = re.compile(r"holdout_int|holdout_r12|legacy_reg|legacy_tune")
_R13_NAME_RE = re.compile(r"reserve_holdout|holdout_r13|tune6k")
_GIT_SHA_RE = re.compile(r"^[0-9a-fA-F]{7,40}$")

GATE0_REQUIRED_GATES: tuple[str, ...] = ("G1", "G2", "G3", "G4", "G5", "G6", "G7")

# Canonical core source files required in `pre_train_audit_signoff.json` for real training launches
GEN6_CORE_AUDIT_FILES: tuple[str, ...] = (
    "src/analysis/flavour/gen5/geometry_p0.py",
    "src/analysis/flavour/gen5/fast_rdf_extractor.hpp",
    "src/analysis/flavour/gen5/build_csr_cache_rdf.py",
    "src/analysis/flavour/gen6/config.py",
    "src/analysis/flavour/gen6/seal_and_governance.py",
    "src/analysis/flavour/gen6/digitizer_and_stress.py",
    "src/analysis/flavour/gen6/data_pipeline.py",
    "src/analysis/flavour/gen6/encoders/silicon_fullpix.py",
    "src/analysis/flavour/gen6/encoders/silicon.py",
    "src/analysis/flavour/gen6/encoders/silicon_gen7.py",
    "src/analysis/flavour/gen6/encoders/calorimeter.py",
    "src/analysis/flavour/gen6/encoders/calorimeter_gen7.py",
    "src/analysis/flavour/gen6/encoders/spectrometer.py",
    "src/analysis/flavour/gen6/fusion/mcs_hgpf_uot.py",
    "src/analysis/flavour/gen6/fusion/varsurprise_lupi.py",
    "src/analysis/flavour/gen6/fusion/topodecay.py",
    "src/analysis/flavour/gen6/fusion/gen7_fusion.py",
    "src/analysis/flavour/gen6/heads/ple_film_heads.py",
    "src/analysis/flavour/gen6/heads/tail_hydralora.py",
    "src/analysis/flavour/gen6/heads/taushell_fmpe.py",
    "src/analysis/flavour/gen6/models/unified_gen6.py",
    "src/analysis/flavour/gen6/losses_and_opt.py",
    "src/analysis/flavour/gen6/pretrain_phase0c.py",
    "src/analysis/flavour/gen6/train_phase1_wsd.py",
    "src/analysis/flavour/gen6/train_phase2_tail.py",
    "src/analysis/flavour/gen6/eval_and_profile.py",
)


class Gate0BlockerError(RuntimeError):
    """Raised when a training job attempts to start without a valid Gate-0 audit signoff."""


def compute_file_sha256(path: str | Path) -> str:
    """Compute hex SHA-256 digest of a file using 1 MiB streaming chunks."""
    h = hashlib.sha256()
    with Path(path).open("rb") as fh:
        while True:
            buf = fh.read(1 << 20)
            if not buf:
                break
            h.update(buf)
    return h.hexdigest()


def verify_freeze_manifest(manifest_path: str | Path) -> dict[str, Any]:
    """Validate a one-shot Gen6 freeze manifest before unlocking `Gen6-Holdout-Int (r==12)`."""
    p = Path(manifest_path)
    if not p.is_file():
        raise SealViolationError(f"Freeze manifest not found: {p}")
    data = json.loads(p.read_text(encoding="utf-8"))
    if not isinstance(data, dict):
        raise SealViolationError(f"Freeze manifest must be a JSON object: {p}")
    git_sha = str(data.get("git_sha", "")).strip()
    cfg_sha = str(data.get("config_sha256", "")).strip()
    if len(git_sha) < 7 or len(cfg_sha) != 64:
        raise SealViolationError(
            f"Invalid freeze manifest {p}: requires non-empty git_sha (>=7 hex) and 64-char config_sha256."
        )
    if data.get("git_dirty", True):
        raise SealViolationError(f"Freeze manifest {p} has git_dirty=True; clean commit required to unlock r==12.")
    return data


def _check_single_gen6_path_str(
    raw: str,
    *,
    authorize_gen6_holdout_r12: bool,
    freeze_manifest_path: str | Path | None,
    freeze_manifest_verified: bool,
) -> Path:
    p = assert_unsealed_path(raw)
    norm = str(p).replace("\\", "/")
    low = norm.lower()

    if _DEPRECATED_TOKEN_RE.search(low) is not None:
        raise SealViolationError(f"Deprecated/forbidden dataset path in Gen6: {norm}")
    if "1008" in low:
        for tok in _NON_ALNUM_SPLIT_RE.split(low):
            if not tok or _HEX_DIGEST_TOKEN_RE.match(tok) is not None:
                continue
            if _DEPRECATED_RUN_RE.search(tok) is not None:
                raise SealViolationError(f"Deprecated/forbidden dataset path in Gen6: {norm}")

    if _R15_NAME_RE.search(low) is not None:
        raise SealViolationError(f"Retired Gen5 holdout (r==15) is permanently blocked in Gen6: {norm}")

    if _R13_NAME_RE.search(low) is not None:
        raise SealViolationError(f"Gen6-Reserve-Holdout (r==13) is locked: {norm}")

    def _check_r12_unlock(reason: str) -> None:
        if not authorize_gen6_holdout_r12:
            raise SealViolationError(
                f"Gen6-Holdout-Int (r==12) is locked ({reason}): {norm}. "
                "Requires --authorize-gen6-holdout-r12 with verified freeze manifest."
            )
        if freeze_manifest_path is None:
            raise SealViolationError(
                f"Gen6-Holdout-Int (r==12) unlock requires a valid freeze_manifest_path: {norm}"
            )
        if not freeze_manifest_verified:
            verify_freeze_manifest(freeze_manifest_path)

    if _R12_NAME_RE.search(low) is not None:
        _check_r12_unlock("filename token")

    for m_rmod in _SHARD_RMOD_RE.finditer(low):
        r_tok = int(m_rmod.group(1))
        if r_tok >= 16:
            raise SealViolationError(f"Sealed split modulus r={r_tok} permanently blocked: {norm}")
        if r_tok == 15:
            raise SealViolationError(f"Retired Gen5 holdout modulus r=15 blocked in Gen6: {norm}")
        if r_tok == 13:
            raise SealViolationError(f"Reserve holdout modulus r=13 locked: {norm}")
        if r_tok == 12:
            _check_r12_unlock("shard modulus r12")

    parsed = parse_mc8588_chunk_id(norm)
    if parsed is None:
        m_alt = _MC8588_ALT_CHUNK_RE.search(norm)
        if m_alt is not None:
            parsed = (int(m_alt.group(1)), int(m_alt.group(2)))
    if parsed is not None:
        _, chunk_id = parsed
        r = chunk_id % 20
        if r >= 16:
            raise SealViolationError(f"Sealed chunk {chunk_id} (r={r}) permanently blocked: {norm}")
        if r == 15:
            raise SealViolationError(f"Retired Gen5 holdout chunk {chunk_id} (r=15) blocked in Gen6: {norm}")
        if r == 13:
            raise SealViolationError(f"Reserve holdout chunk {chunk_id} (r=13) locked: {norm}")
        if r == 12:
            _check_r12_unlock(f"chunk {chunk_id} r=12")

    return p


def assert_gen6_unsealed_path(
    path: str | Path,
    *,
    authorize_gen6_holdout_r12: bool = False,
    freeze_manifest_path: str | Path | None = None,
    freeze_manifest_verified: bool = False,
    resolve_symlinks: bool = True,
) -> Path:
    """Enforce Gen6 zero-exception blinding on raw, absolute, AND symlink-resolved file paths.

    Hard-blocks:
      - Permanent sealed paths: `r >= 16` (`Cal-A`, `Cut-B`), `Confirm`, `shards/100..149`,
        `sealed_truth_meta/`, deprecated `10081-10084`, `v6_clean_v3`, `l2_ssl_300k`.
      - Retired Gen5 holdout `r == 15` (`dev_holdout*`, `r15`).
      - `r == 13` (`Gen6-Reserve-Holdout`, `tune6k`, `r13`).
      - `r == 12` (`Gen6-Holdout-Int`, `legacy_reg`, `r12`) unless BOTH
        `authorize_gen6_holdout_r12=True` AND a valid `freeze_manifest_path` are verified.
    """
    raw = str(path).replace("\\", "/")
    p = _check_single_gen6_path_str(
        raw,
        authorize_gen6_holdout_r12=authorize_gen6_holdout_r12,
        freeze_manifest_path=freeze_manifest_path,
        freeze_manifest_verified=freeze_manifest_verified,
    )
    # Check absolute path (catches relative paths after os.chdir into a sealed directory)
    try:
        abs_raw = os.path.abspath(raw).replace("\\", "/")
    except Exception:
        abs_raw = raw
    if abs_raw != raw:
        _check_single_gen6_path_str(
            abs_raw,
            authorize_gen6_holdout_r12=authorize_gen6_holdout_r12,
            freeze_manifest_path=freeze_manifest_path,
            freeze_manifest_verified=freeze_manifest_verified,
        )
    # Resolve symlinks (catches benign-named symlinks pointing to sealed files!)
    if resolve_symlinks:
        try:
            real_raw = os.path.realpath(abs_raw).replace("\\", "/")
        except Exception:
            real_raw = abs_raw
        if real_raw != abs_raw and real_raw != raw:
            _check_single_gen6_path_str(
                real_raw,
                authorize_gen6_holdout_r12=authorize_gen6_holdout_r12,
                freeze_manifest_path=freeze_manifest_path,
                freeze_manifest_verified=freeze_manifest_verified,
            )
    return p


def assert_pure_ssl_zero_truth(columns_or_keys: Iterable[str]) -> None:
    """Hard-verify `Gen6-Pure-SSL (r == 14)` contains ZERO truth columns (`truth_columns_count == 0`)."""
    leaked = sorted(k for k in columns_or_keys if is_forbidden_truth_key(str(k)))
    if leaked:
        raise SealViolationError(
            f"Gen6-Pure-SSL (r==14) truth-column violation (truth_columns_count={len(leaked)} != 0): {leaked}"
        )


def assert_holdout_legacy_tune_excluded(
    r_mod20: int,
    *,
    is_legacy_tune_screen: np.ndarray | None = None,
    is_legacy_tune6k: np.ndarray | None = None,
) -> None:
    """Verify `r==12\\Tune2k` and `r==13\\Tune6k` legacy Tune contamination exclusion."""
    if r_mod20 == 12:
        if is_legacy_tune_screen is None:
            raise SealViolationError(
                "Gen6-Holdout-Int (r==12) requires explicit `is_legacy_tune_screen` exclusion verification."
            )
        n_bad = int(np.sum(np.asarray(is_legacy_tune_screen, dtype=bool)))
        if n_bad > 0:
            raise SealViolationError(
                f"Gen6-Holdout-Int (r==12) contamination: {n_bad} legacy Tune2k rows were NOT excluded!"
            )
    elif r_mod20 == 13:
        if is_legacy_tune6k is None:
            raise SealViolationError(
                "Gen6-Reserve-Holdout (r==13) requires explicit `is_legacy_tune6k` exclusion verification."
            )
        n_bad = int(np.sum(np.asarray(is_legacy_tune6k, dtype=bool)))
        if n_bad > 0:
            raise SealViolationError(
                f"Gen6-Reserve-Holdout (r==13) contamination: {n_bad} legacy Tune6k rows were NOT excluded!"
            )


_GEN6_LOCK = threading.Lock()
_AUDIT_TLS = threading.local()
_ACTIVE_GEN6_GUARDS: list["Gen6SealAuditGuard"] = []
_GEN6_HOOK_INSTALLED = False


def _gen6_audit_hook(event: str, args: tuple[Any, ...]) -> None:
    if event not in ("open", "os.stat", "os.scandir", "os.listdir"):
        return
    if not _ACTIVE_GEN6_GUARDS or not args:
        return
    # Thread-local re-entrancy guard prevents RecursionError when resolving realpath()!
    if getattr(_AUDIT_TLS, "in_hook", False):
        return
    target = args[0]
    if isinstance(target, int):
        return
    try:
        path_str = os.fspath(target) if hasattr(target, "__fspath__") else str(target)
    except Exception:
        return
    if isinstance(path_str, bytes):
        path_str = path_str.decode("utf-8", errors="ignore")

    guards = list(_ACTIVE_GEN6_GUARDS)
    # Allow r==12 ONLY if every active guard explicitly authorized it with a pre-verified manifest
    auth_r12 = all(
        g.authorize_gen6_holdout_r12 and g.freeze_manifest_path is not None and g._freeze_manifest_verified
        for g in guards
    )
    manifest_p = guards[0].freeze_manifest_path if (auth_r12 and guards) else None
    _AUDIT_TLS.in_hook = True
    try:
        assert_gen6_unsealed_path(
            path_str,
            authorize_gen6_holdout_r12=auth_r12,
            freeze_manifest_path=manifest_p,
            freeze_manifest_verified=auth_r12,
            resolve_symlinks=True,
        )
    except SealViolationError as exc:
        for g in guards:
            g.violations.append(f"{event}:{path_str}")
        raise exc
    finally:
        _AUDIT_TLS.in_hook = False


class Gen6SealAuditGuard:
    """Kernel-level runtime audit-hook guard enforcing all Gen6 blinding & holdout red lines."""

    def __init__(
        self,
        *,
        authorize_gen6_holdout_r12: bool = False,
        freeze_manifest_path: str | Path | None = None,
    ) -> None:
        self.authorize_gen6_holdout_r12 = bool(authorize_gen6_holdout_r12)
        self.freeze_manifest_path = Path(freeze_manifest_path) if freeze_manifest_path is not None else None
        self._freeze_manifest_verified = False
        if self.authorize_gen6_holdout_r12:
            if self.freeze_manifest_path is None:
                raise SealViolationError("authorize_gen6_holdout_r12=True requires freeze_manifest_path.")
            verify_freeze_manifest(self.freeze_manifest_path)
            self._freeze_manifest_verified = True
        self.violations: list[str] = []
        self._inner = SealAuditGuard()

    def check_path(self, path: str | Path) -> Path:
        try:
            return assert_gen6_unsealed_path(
                path,
                authorize_gen6_holdout_r12=self.authorize_gen6_holdout_r12,
                freeze_manifest_path=self.freeze_manifest_path,
                freeze_manifest_verified=self._freeze_manifest_verified,
            )
        except SealViolationError:
            self.violations.append(f"check_path:{path}")
            raise

    def check_chunk_modulus(self, r_mod20: int) -> None:
        r = int(r_mod20) % 20 if r_mod20 >= 0 else int(r_mod20)
        if r < 0 or r >= 16:
            self.violations.append(f"modulus:r={r}")
            raise SealViolationError(f"Permanently sealed modulus r={r} blocked by Gen6SealAuditGuard.")
        if r == 15:
            self.violations.append("modulus:r=15")
            raise SealViolationError("Retired Gen5 holdout modulus r=15 blocked by Gen6SealAuditGuard.")
        if r == 13:
            self.violations.append("modulus:r=13")
            raise SealViolationError("Gen6-Reserve-Holdout modulus r=13 blocked by Gen6SealAuditGuard.")
        if r == 12 and not (self.authorize_gen6_holdout_r12 and self.freeze_manifest_path is not None):
            self.violations.append("modulus:r=12")
            raise SealViolationError("Gen6-Holdout-Int modulus r=12 blocked by Gen6SealAuditGuard.")

    def check_pure_ssl_keys(self, keys: Iterable[str]) -> None:
        try:
            assert_pure_ssl_zero_truth(keys)
        except SealViolationError:
            self.violations.append("pure_ssl_truth_leak")
            raise

    def __enter__(self) -> "Gen6SealAuditGuard":
        global _GEN6_HOOK_INSTALLED
        self._inner.__enter__()
        with _GEN6_LOCK:
            if not _GEN6_HOOK_INSTALLED:
                sys.addaudithook(_gen6_audit_hook)
                _GEN6_HOOK_INSTALLED = True
            _ACTIVE_GEN6_GUARDS.append(self)
        return self

    def __exit__(self, exc_type, exc_val, exc_tb) -> bool:
        with _GEN6_LOCK:
            if self in _ACTIVE_GEN6_GUARDS:
                _ACTIVE_GEN6_GUARDS.remove(self)
        self._inner.__exit__(exc_type, exc_val, exc_tb)
        self.violations.extend(v for v in self._inner.violations if v not in self.violations)
        return False


class Gate0SignoffVerifier:
    """Hard pre-training blocker validating `pre_train_audit_signoff.json` (`Gate-0 / G1-G7`).

    Verifies:
      1. Signoff file exists and parses as JSON.
      2. `gate0_open_blockers == 0`.
      3. `auditor_independent is True` (fresh independent subagent audit).
      4. All 7 gates (`G1..G7`) are explicitly signed off as passed (`"PASS"` or `True`).
      5. `audited_files` is non-empty and EVERY listed source file exists on disk with an
         exact live SHA-256 match (zero post-audit tampering or drift!).
    """

    def __init__(self, repo_root: str | Path | None = None) -> None:
        if repo_root is None:
            # Resolve repository root from src/analysis/flavour/gen6/seal_and_governance.py
            self.repo_root = Path(__file__).resolve().parents[4]
        else:
            self.repo_root = Path(repo_root)

    def _resolve_audited_path(self, raw_path: str) -> Path:
        p = Path(raw_path)
        if p.is_absolute():
            return p
        return self.repo_root / p

    def verify(
        self,
        signoff_path: str | Path | None,
        *,
        required_files: Iterable[str | Path] | None = None,
        require_core_files: bool = False,
        check_git_head: bool = False,
    ) -> dict[str, Any]:
        """Verify `pre_train_audit_signoff.json`; raise `Gate0BlockerError` on any failure."""
        if signoff_path is None:
            raise Gate0BlockerError(
                "Gate-0 launch blocked: `pre_train_audit_signoff.json` path was not provided. "
                "Complete fresh-subagent Line-1-to-EOF G1-G7 audit before launching any training run."
            )
        p = Path(signoff_path)
        if not p.is_file():
            raise Gate0BlockerError(
                f"Gate-0 launch blocked: signoff file does not exist: {p}"
            )
        try:
            data = json.loads(p.read_text(encoding="utf-8"))
        except Exception as exc:
            raise Gate0BlockerError(f"Gate-0 launch blocked: malformed JSON in {p}: {exc}") from exc

        if not isinstance(data, Mapping):
            raise Gate0BlockerError(f"Gate-0 launch blocked: expected JSON object in {p}")

        open_blockers = data.get("gate0_open_blockers")
        if not isinstance(open_blockers, int) or isinstance(open_blockers, bool) or open_blockers != 0:
            raise Gate0BlockerError(
                f"Gate-0 launch blocked: gate0_open_blockers={open_blockers!r} (must be integer 0)."
            )

        if data.get("auditor_independent") is not True:
            raise Gate0BlockerError(
                "Gate-0 launch blocked: auditor_independent must be True (fresh independent subagent required)."
            )

        git_sha = str(data.get("git_sha", "")).strip()
        if _GIT_SHA_RE.fullmatch(git_sha) is None:
            raise Gate0BlockerError(
                f"Gate-0 launch blocked: invalid or missing hex git_sha={git_sha!r} (requires 7-40 hex chars)."
            )
        if check_git_head and (self.repo_root / ".git").exists():
            try:
                head_sha = subprocess.check_output(
                    ["git", "-C", str(self.repo_root), "rev-parse", "HEAD"],
                    text=True,
                ).strip()
            except Exception as exc:
                raise Gate0BlockerError(f"Gate-0 launch blocked: failed to verify git HEAD: {exc}") from exc
            if not head_sha.lower().startswith(git_sha.lower()):
                raise Gate0BlockerError(
                    f"Gate-0 launch blocked: signoff git_sha={git_sha!r} does not match live HEAD={head_sha[:12]!r}."
                )

        gates = data.get("gates")
        if not isinstance(gates, Mapping):
            raise Gate0BlockerError("Gate-0 launch blocked: missing `gates` mapping for G1..G7.")
        failed_gates: list[str] = []
        for g_id in GATE0_REQUIRED_GATES:
            val = gates.get(g_id)
            passed = (val is True) or (isinstance(val, str) and val.strip().upper() == "PASS")
            if isinstance(val, Mapping):
                st = val.get("status")
                passed = (st is True) or (isinstance(st, str) and st.strip().upper() == "PASS")
            if not passed:
                failed_gates.append(f"{g_id}={val!r}")
        if failed_gates:
            raise Gate0BlockerError(
                f"Gate-0 launch blocked: unsigned or failed gates: {', '.join(failed_gates)}"
            )

        audited_files = data.get("audited_files")
        if not isinstance(audited_files, Mapping) or len(audited_files) == 0:
            raise Gate0BlockerError(
                "Gate-0 launch blocked: `audited_files` must be a non-empty mapping of file -> sha256."
            )

        verified_paths: set[Path] = set()
        mismatches: list[str] = []
        for raw_fp, meta in audited_files.items():
            expected_sha = meta.get("sha256") if isinstance(meta, Mapping) else meta
            if not isinstance(expected_sha, str) or len(expected_sha.strip()) != 64:
                mismatches.append(f"{raw_fp}: invalid sha256 {expected_sha!r}")
                continue
            resolved = self._resolve_audited_path(str(raw_fp))
            if not resolved.is_file():
                mismatches.append(f"{raw_fp}: file missing on disk ({resolved})")
                continue
            actual_sha = compute_file_sha256(resolved)
            if actual_sha.lower() != expected_sha.strip().lower():
                mismatches.append(
                    f"{raw_fp}: SHA-256 drift (signed={expected_sha[:12]}.. vs live={actual_sha[:12]}..)"
                )
                continue
            verified_paths.add(resolved.resolve())

        if mismatches:
            raise Gate0BlockerError(
                "Gate-0 launch blocked: audited source file SHA-256 verification failed:\n  - "
                + "\n  - ".join(mismatches)
            )

        eff_required = list(required_files) if required_files is not None else (
            list(GEN6_CORE_AUDIT_FILES) if require_core_files else []
        )
        if eff_required:
            missing_req: list[str] = []
            for req in eff_required:
                rp = self._resolve_audited_path(str(req)).resolve()
                if rp not in verified_paths:
                    missing_req.append(str(req))
            if missing_req:
                raise Gate0BlockerError(
                    f"Gate-0 launch blocked: required source files not covered by signoff: {missing_req}"
                )

        return {
            "verified": True,
            "signoff_path": str(p),
            "signoff_sha256": compute_file_sha256(p),
            "git_sha": git_sha,
            "gate0_open_blockers": 0,
            "n_audited_files": len(verified_paths),
        }

    def require_or_smoke(
        self,
        signoff_path: str | Path | None,
        *,
        smoke_test_only: bool = False,
        required_files: Iterable[str | Path] | None = None,
        check_git_head: bool = True,
    ) -> dict[str, Any]:
        """CLI helper: enforce full `verify()` (core Gen6 files + git HEAD) unless `--smoke-test-only`."""
        if smoke_test_only:
            return {
                "verified": False,
                "smoke_test_only": True,
                "gate0_open_blockers": -1,
            }
        return self.verify(
            signoff_path,
            required_files=required_files,
            require_core_files=(required_files is None),
            check_git_head=check_git_head,
        )
