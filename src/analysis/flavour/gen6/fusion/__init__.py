"""Pinpoint-Gen6 Fusion and Decay Reasoning modules (Stage III & Stage IV)."""

from __future__ import annotations

from analysis.flavour.gen6.fusion.gen7_fusion import (
    Cl13EquivariantMVRMSNorm,
    Gen7CrossModalFlexFusion,
    Gen7FlashLGATr,
    Gen7StaticBiasMIParT,
    Gen7TopoDecayReasoner,
    compute_pairwise_invariants_18d_fp32,
)
from analysis.flavour.gen6.fusion.mcs_hgpf_uot import (
    CleanGlobalGatedFusion,
    MCSHGPFUOTAssociation,
    SplitMCSHGPFUOT,
)
from analysis.flavour.gen6.fusion.topodecay import (
    BrokenCl13GATr,
    CleanFastMTTv2,
    TopoDecayReasoner,
    compute_pairwise_skew_dca_fp64,
    lightcone_minkowski_inner_fp32,
)
from analysis.flavour.gen6.fusion.varsurprise_lupi import (
    M3VarJEPASurpriseLUPI,
    strip_silicon_observables,
)

__all__ = [
    "SplitMCSHGPFUOT",
    "MCSHGPFUOTAssociation",
    "CleanGlobalGatedFusion",
    "M3VarJEPASurpriseLUPI",
    "strip_silicon_observables",
    "TopoDecayReasoner",
    "BrokenCl13GATr",
    "CleanFastMTTv2",
    "compute_pairwise_skew_dca_fp64",
    "lightcone_minkowski_inner_fp32",
    "Gen7CrossModalFlexFusion",
    "Gen7StaticBiasMIParT",
    "Cl13EquivariantMVRMSNorm",
    "Gen7FlashLGATr",
    "Gen7TopoDecayReasoner",
    "compute_pairwise_invariants_18d_fp32",
]
