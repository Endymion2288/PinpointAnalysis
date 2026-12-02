# Pinpoint-Gen6 面向编码代理的工程实现技术设计

- **文档定位**：Pinpoint-Gen6 研究蓝图 Deliverable 7（可直接交付 Coding Agents 实施的软件工程、接口、数据管线、自动化测试与治理规范）。
- **关联文档**：
  - 架构设计源头：[04_proposed_gen6_architecture.md](04_proposed_gen6_architecture.md)
  - 源码、文献与研究提案：[01_current_architecture_and_bottleneck_audit.md](01_current_architecture_and_bottleneck_audit.md)、[02_comprehensive_literature_review.md](02_comprehensive_literature_review.md)、[03_candidate_research_proposals.md](03_candidate_research_proposals.md)
  - 实验与发表路线：[05_controlled_experimental_roadmap.md](05_controlled_experimental_roadmap.md)、[06_prioritisation_and_publication_strategy.md](06_prioritisation_and_publication_strategy.md)
- **仓库合规硬约束（`AGENTS.md`）**：
  - 严禁破坏 `src/analysis/flavour/gen5/` 已冻结的 Stage 336/337 复现链；所有上游修复必须采用向后兼容的显式开关，全部 Gen6 新实现统一置于 **`src/analysis/flavour/gen6/`**、配置文件置于 **`roadmap/gen6/configs/`**、单元测试置于 **`tests/test_gen6_*.py`**。
  - Python 3.12，4 空格缩进，`snake_case` 函数/模块，`PascalCase` 类，大写常量，`analysis.*` 绝对导入；所有运行产物、日志与模型权重写入 `/eos/home-x/xcheng/FASER/Pinpoint/results/gen6/`，提交脚本置于 `~/condor/Pinpoint/gen6/`；禁止将大文件或 checkpoint 纳入 Git。

---

## 1. 精确文件映射表（上游兼容补丁 + Gen6 模块树）

### 1.1 上游 C++ / Python 物理与硬件修复清单（保留 Gen5 默认兼容）

| 现有文件与精确行号 | 变更性质 | 编码代理精确实施指令 |
| :--- | :---: | :--- |
| `src/analysis/flavour/gen5/fast_rdf_extractor.hpp:1027,1160-1188,1278-1360` | 兼容扩展 | 1. 新增函数参数 `bool input_already_saturated = false`（通过 provenance 判断 `Pinpoint_G4@48a9e3d`，若为 `true` 跳过 `L1027` 二次 `14400*(1-exp(-pe/14400))` 饱和，防压顶至 `9,102.5 PE`）；<br/>2. 硅像素簇截断（`L1188`）新增 `bool dark_safe_priority = true`，按优先级键 `I(edep > 0.24 MIP \|\| n_pix >= 2)*1000.0 - z_plane + 0.1*edep` 截断前 `N_MAX_CLUSTERS = 4096`，防 `PixDark=1e-5`（`~8,200` 过阈暗像素）驱逐真电离簇；<br/>3. 同步提取并导出 `pix_parent_tid (int32)` 与 `pix_parent_pdg (int16)`；<br/>4. 在磁谱仪提取块实现 `0.1 mm` 同站欧氏距离去重。 |
| `src/analysis/flavour/gen5/build_csr_cache_rdf.py:445-447,682-685` | 兼容扩展 | 1. 新增保存键 `pix_parent_tid (int32)`、`pix_parent_pdg (int16)`、`sig44_label (uint8)`（从既有 MC 初末态粒子 PDG 确定性映射 44 类衰变签名）与 `mc_provenance_id (uint8: 0=dbbdb51, 1=48a9e3d)`；<br/>2. 新增 `--format mmap_dir` 模式，按 `r_mod20` 写出 10+1 个零压缩 `numpy.memmap` 分片目录，支持全量 `2.55M` 零解压卡顿流式训练。 |
| `src/analysis/flavour/gen5/geometry_p0.py:94-103` | 增量导出 | 保留现有全部常量；新增 `load_material_budget_table_72() -> np.ndarray` 返回 `(72, 3)` 静态探测器常数（`[dz_mm, delta_x0, delta_lambda_i]`）与 `get_w_radlen_cum_mm()`（供 Highland-MCS 积分与 `Transport-Hydra` 读取）。 |
| `src/analysis/flavour/gen5/phase1_multimodal_3d.py` (`_amp_dtype_for_device`) + `nsbi_phase5_closure.py:3550`, `mine_train400k_ht.py:340`, `run_phase1_e1_ladder.py:540` | Bug 修复 | 将全部 4 处 `torch.cuda.is_bf16_supported()` 统一修正为 `torch.cuda.is_bf16_supported(including_emulation=False)`，根除本机 Tesla T4 (`sm_75`) 误启软件模拟 BF16（恢复硬件 FP16 Tensor Core）。 |

### 1.2 新建 `src/analysis/flavour/gen6/` 与 `tests/` 完整目录树

```text
src/analysis/flavour/gen6/
├── __init__.py
├── config.py                      # Gen6Config / Tier 预设 (small_8m, medium_18m, large_32m) / 10 正交因果分支 (12 配置字段)
├── seal_and_governance.py         # Gen6SealAuditGuard (强阻断 r>=16, r==15, r==12\Tune2k, r==13\Tune6k)
├── digitizer_and_stress.py        # DifferentiablePinpointDigitizer (单次饱和/17&580um SCT涂抹/Rényi时间/16,489暗噪/非对称Birks) + StressGen6-Realistic
├── data_pipeline.py               # Gen6MmapCSRDataset + GPU向量化CSR散射 + 8档静态桶/varlen + Pure-SSL混批 + K=5 OOF挖掘CLI
├── encoders/
│   ├── __init__.py
│   ├── calorimeter.py             # CleanDAMPEDesat(无f_late,真3D pmu_xyz) + MaskedRMSNormStereoNexus(全54站+64子簇) + TransportHydraCalEncoder
│   ├── silicon.py                 # CoincidencePTv3Encoder + MaskFormerTrackVtxDecoder + FP64 NDIVEBilloir + BremMoliereKalmanNet
│   └── spectrometer.py            # CleanSmearedSpectrometerEncoder (10清洁特征, 0死零列)
├── fusion/
│   ├── __init__.py
│   ├── mcs_hgpf_uot.py            # Highland-MCS散射锥偏置 + 5步FP32对数域半松弛含汇点Sinkhorn/超图能量守恒粒子流 + PID [Shared||Unique]
│   ├── varsurprise_lupi.py        # 3-Mode M3-VarJEPA 8D H_null物理意外度 + 前景掩码 Si+Cal->Cal-Only 特权蒸馏
│   └── topodecay.py               # 单次FP64 64x64 DCA + MIParT / 光锥FP32 Broken-Cl(1,3)-GATr + Ultrametric True-LCAG + Topographs + CleanFastMTT-v2 + Anti-Drowning
├── heads/
│   ├── __init__.py
│   ├── ple_film_heads.py          # ObservableFiLM + 2层3簇TaskPLE + 不可变Stage-1主头 (无sally_head)
│   ├── taushell_fmpe.py           # 5D质量壳OT-CFM逆运动学后验头 (6步中点雅可比迹 / 1步蒸馏)
│   └── tail_hydralora.py          # 主任务0.0000漂移 SpectralTailHydraLoRAWrapper (r=16, ||dW||_2 <= kappa)
├── models/
│   ├── __init__.py
│   └── unified_gen6.py            # PinpointGen6UnifiedNet 顶层组装与严格 Gate-A 断言
├── losses_and_opt.py              # PrimaryFlooredEMAFAMO, Muon+AdamW(LLRD), WSD+PhysicsSAM, DINOv3GramAnchor, HTSOPAPAUCLoss, MartingaleTailGuard, UnbinnedProfileINFERNOv2
├── pretrain_phase0c.py            # Phase-0C Pinpoint-SuperJEPA (零泄漏在线重算掩码 + 分域SIGReg + Tobit + Sophon-44) CLI
├── train_phase1_wsd.py            # Phase-1 全量2.55M WSD流式 + K=5 OOF动态RN-LA冷却 + Greedy Soup CLI
├── train_phase2_tail.py           # Phase-2 零漂移Tail-HydraLoRA + Unbinned INFERNO-v2 + Support-Damped CARL & NSBI闭合 CLI
└── eval_and_profile.py            # 统一记分卡 (McNemar/DeLong/chunk-bootstrap CI/FlopCounterMode/VRAM/吞吐) + Freeze Manifest 生成器

roadmap/gen6/configs/
├── p0_clean_8m.yaml               # Stage G6-0 清洁高速基线
├── pilot_a_superjepa.yaml         # 单因子 Pilot: Branch A
├── pilot_b1_mcs_uot.yaml          # 单因子 Pilot: Branch B1
├── pilot_b2_varsurprise.yaml      # 单因子 Pilot: Branch B2
├── pilot_c1_maskndive.yaml        # 单因子 Pilot: Branch C1
├── pilot_c2_topodecay.yaml        # 单因子 Pilot: Branch C2
├── pilot_d1_ple_famo_muon.yaml    # 单因子 Pilot: Branch D1
├── pilot_d2_hydralora_inferno.yaml# 单因子 Pilot: Branch D2
├── pilot_beyond_1_2_3.yaml        # 单因子 Pilot: Beyond-1/2/3
└── flagship_gen6_m_18m.yaml       # 主力组合旗舰配置

tests/
├── test_gen6_unit_and_shapes.py
├── test_gen6_truth_leakage.py
├── test_gen6_masking_leakage.py
├── test_gen6_numerical_stability.py
└── test_gen6_statistical_contracts.py
```

---

## 2. Python 3.12 / PyTorch 2.7 类型化模块接口与张量契约

```python
from __future__ import annotations

from dataclasses import dataclass
from typing import Literal, Mapping, TypedDict
import torch
from torch import nn


@dataclass(frozen=True)
class Gen6Config:
    """Single source of truth for PinpointGen6UnifiedNet architecture & causal branches."""

    tier: Literal["small_8m", "medium_18m", "large_32m"] = "medium_18m"
    d_si: int = 192
    d_cal: int = 192
    d_fuse: int = 384
    n_trk_slots: int = 48
    n_vtx_slots: int = 8              # [0:PV, 1..4:multi-SV, 5..6:1p-Kink, 7:W-int]
    n_cal_subclusters: int = 64       # <=64 3D sub-showers across ALL 54 stations
    n_spec_slots: int = 8
    n_particle_slots: int = 64        # +1 dustbin sink inside MCS-HGPF-UOT

    # Mandatory Gen6-P0 clean physics guards (must stay True in all Gen6 experiments)
    enable_p0_clean_fixes: bool = True
    enforce_sct_smearing: bool = True         # sigma_x=0.58 mm, sigma_y=0.017 mm + 0.1 mm dedup
    enable_renyi_time_cleanse: bool = True    # eliminates dbbdb51 track-multiplicity f_late artifact
    dark_safe_mip_thr: float = 0.24           # protects against 48a9e3d PixDark=1e-5 4096 eviction

    # 10 orthogonal causal branches (12 config fields: Beyond-3 has 2 sub-flags
    # cal_backbone + decay_equiv; Branch D1 pairs mtl_head_mode + optimizer)
    pretrain_mode: Literal["none", "phase0b_clean", "superjepa_p0c"] = "superjepa_p0c"
    cal_backbone: Literal["masked_stereo_nexus", "transport_hydra"] = "masked_stereo_nexus"
    silicon_mode: Literal["clean_dual_si", "ptv3_maskndive"] = "ptv3_maskndive"
    kalman_mode: Literal["clean_highland_fg", "brem_moliere_kalmannet"] = "brem_moliere_kalmannet"
    fusion_mode: Literal["clean_global_gated", "mcs_hgpf_uot"] = "mcs_hgpf_uot"
    enable_varsurprise_lupi: bool = True
    decay_mode: Literal["clean_lcag_fastmtt_v2", "topodecay_mipart"] = "topodecay_mipart"
    decay_equiv: Literal["mipart", "broken_plucker_gatr"] = "mipart"
    enable_taushell_fmpe: bool = False
    mtl_head_mode: Literal["clean_moe_54st", "observable_film_ple"] = "observable_film_ple"
    optimizer: Literal["adamw_wsd_famo", "hybrid_muon_adamw"] = "hybrid_muon_adamw"
    stage2_mode: Literal["head_a_only", "spectral_hydralora_inferno2"] = "spectral_hydralora_inferno2"

    # Precision & torch.compile policy
    enable_torch_compile: bool = True
    compile_mode: str = "reduce-overhead"
    dropout: float = 0.08


class Gen6ObservableBatch(TypedDict, total=False):
    """Strict pure-observable input contract (ZERO truth keys or rn_log_u7 allowed in forward())."""
    # Compact GPU CSR calorimeter inputs (unpacked on-device via vectorized scatter_)
    bar_pe_sat: torch.Tensor          # (N_bars_tot,) float32 [PE, single-sat <=14400]
    bar_time_ns: torch.Tensor         # (N_bars_tot,) float32 [ns]
    bar_station: torch.Tensor         # (N_bars_tot,) uint8   [0..53]
    bar_view_idx: torch.Tensor        # (N_bars_tot,) uint8   [view*40 + bar_idx]
    bar_cu_seqlens: torch.Tensor      # (B+1,)        int32
    # Bucket-padded silicon clusters (L_p in {128,256,512,768,1024,1536,2048,4096})
    pix_xyz_mm: torch.Tensor          # (B, L_p, 3)   float32 [mm]
    pix_edep_mip: torch.Tensor        # (B, L_p)      float32 [MIP]
    pix_plane: torch.Tensor           # (B, L_p)      uint8   [0..14]
    pix_n_pix: torch.Tensor           # (B, L_p)      uint8
    pix_valid: torch.Tensor           # (B, L_p)      bool
    # Spectrometer hits & clean summaries (zero dead-zero padding columns)
    spec_xy_mm: torch.Tensor          # (B, 32, 2)    float32 [mm]
    spec_station: torch.Tensor        # (B, 32)       uint8   [0..2]
    spec_valid: torch.Tensor          # (B, 32)       bool
    spec_feat_clean: torch.Tensor     # (B, 10)       float32 [fixed 3D pmu_xyz inputs]
    global_feat_clean: torch.Tensor   # (B, 23)       float32
    o_route: torch.Tensor             # (B, 8)        float32 [pure-obs regime + summaries]
    v_anchor_mm: torch.Tensor         # (B, 3)        float32 [mm; online-recomputed when masked]
    regime_obs_id: torch.Tensor       # (B,)          int64   [0:F30, 1:Interm, 2:Scint, 3:InBore]
    has_si_obs: torch.Tensor          # (B,)          bool
    mc_provenance_id: torch.Tensor    # (B,)          uint8   [0:dbbdb51, 1:48a9e3d]


class DifferentiablePinpointDigitizer(nn.Module):
    """Layer 0: Provenance single-sat guard, 17/580um SCT smear + 0.1mm dedup, Renyi 3rd-PE time,
    full 16,489-hit Poisson PixDark + >0.24 MIP priority gate, and e/h-asymmetric Birks."""
    def forward(
        self,
        batch: Gen6ObservableBatch,
        nu_det: torch.Tensor | None = None,   # (B, 6) [birks, eh, escale, tts, dark, sct]
        *,
        eval_canonical: bool = True,
        rng_seed: int | None = None,
    ) -> Gen6ObservableBatch: ...


class MaskedStereoCalEncoder(nn.Module):
    """All-54-station calorimeter encoder: CleanDAMPEDesat (no f_late, true 3D pmu_xyz)
    + MaskedRMSNorm2D (zero empty-voxel bias) + Stereo-Nexus/Transport-Hydra + 64 3D sub-showers."""
    def forward(
        self,
        scint_pe_grid: torch.Tensor,          # (B, 2, 54, 40) float32 [PE]
        scint_time_grid: torch.Tensor,        # (B, 2, 54, 40) float32 [ns]
        scint_valid_grid: torch.Tensor,       # (B, 2, 54, 40) bool
        spec_feat_clean: torch.Tensor,        # (B, 10) float32
        v_anchor_mm: torch.Tensor,            # (B, 3) float32 [mm]
    ) -> dict[str, torch.Tensor]:
        """Returns:
          e_hat_grid (B,2,54,40) [MeV], st_h (B,54,d_cal),
          cal_sub_feat (B,64,d_cal), cal_sub_xyz_mm (B,64,3) [mm],
          cal_sub_e_mev (B,64) [MeV], cal_sub_w_mm (B,64,2) [mm], cal_sub_mask (B,64) bool,
          cal_pt_tot_gev (B,2) [GeV], cal_cov_pt_gev2 (B,2,2) [GeV^2], z_cal_s/u (B, d_cal)."""
        ...


class CoincidencePTv3MaskNDIVESilicon(nn.Module):
    """active_si-compacted silicon hierarchy: Dark-Gate Projective-Hilbert PTv3 ->
    48-Slot MaskFormer Tracklets -> Brem-Moliere-KalmanNet -> FP64 Forward-NDIVE-Billoir (8 vtx)."""
    def forward(
        self,
        pix_xyz_mm: torch.Tensor,             # (N_act, L_p, 3) float32 [mm]
        pix_edep_mip: torch.Tensor,           # (N_act, L_p) float32 [MIP]
        pix_plane: torch.Tensor,              # (N_act, L_p) uint8
        pix_n_pix: torch.Tensor,              # (N_act, L_p) uint8
        pix_valid: torch.Tensor,              # (N_act, L_p) bool
        v_anchor_mm: torch.Tensor,            # (N_act, 3) float32 [mm]
        cal_front_bar_e: torch.Tensor,        # (N_act, 12, 40) float32 [MeV] for tangent brem cone
    ) -> dict[str, torch.Tensor]:
        """Returns:
          trk_feat (N_act,48,d_si), trk_state_0 (N_act,48,5), trk_cov_0 (N_act,48,4,4) [fp64],
          trk_mask (N_act,48), kink_log_bf (N_act,48), p_kalman_gev (N_act,48) [GeV],
          vtx_xyz_mm (N_act,8,3) [fp64 mm], vtx_cov_mm2 (N_act,8,3,3) [fp64 mm^2],
          vtx_flight_sig (N_act,8), hit_to_trk_probs (N_act,L_p,49), g_dark (N_act,L_p),
          z_si_s/u (N_act, d_si)."""
        ...


class MCSHGPFUOTAssociation(nn.Module):
    """Stage III: Highland-MCS Mahalanobis cone bias + FP32 5-step log-domain Semi-Relaxed
    Dustbin Sinkhorn (exact source constraint tau_src=inf over 64 particle slots + dustbin e=64,
    KL-relaxed target marginal tau_tgt<inf, ending with explicit log-domain row normalization
    guaranteeing |sum_{e=0}^{64} I_ve - 1| < 1e-6 and exact energy conservation)."""
    def forward(
        self,
        si_out: Mapping[str, torch.Tensor],
        cal_out: Mapping[str, torch.Tensor],
        spec_out: Mapping[str, torch.Tensor],
        has_si_obs: torch.Tensor,             # (B,) bool
    ) -> dict[str, torch.Tensor]:
        """Returns:
          part_feat (B,64,d_fuse), part_p4_gev (B,64,4) [GeV], part_xyz_mm (B,64,3) [mm],
          part_dir (B,64,3), part_charge (B,64), part_mask (B,64) bool,
          part_pid_logits (B,64,6), uot_incidence (B,<=120,65) [fp32 exact row-stochastic],
          cal_neutral_frac (B,64), trk_e_over_p (B,48), z_joint_shared (B, d_fuse)."""
        ...


class TopoDecayReasoner(nn.Module):
    """Stage IV: Single-pass FP64 64x64 skew-DCA -> MIParT (or light-cone FP32 Broken-Cl(1,3)-GATr)
    -> Ultrametric 7-class True-LCAG + 7-Node Topographs -> CleanFastMTT-v2 + Anti-Drowning Readout."""
    def forward(
        self,
        part_dict: Mapping[str, torch.Tensor],
        vtx_dict: Mapping[str, torch.Tensor],
        cal_out: Mapping[str, torch.Tensor],
        spec_out: Mapping[str, torch.Tensor],
    ) -> dict[str, torch.Tensor]:
        """Returns:
          z_iso (B,d_fuse), z_bulk (B,d_fuse), z_kin (B,128),
          true_lcag_logits (B,64,64,7), topograph_assign (B,64,7),
          fastmtt_v2_feat (B,8), nomad_cos_philH (B,), orth_penalty (scalar)."""
        ...


class SpectralTailHydraLoRAWrapper(nn.Module):
    """Phase-2 wrapper freezing Stage-1 W0 with mathematically guaranteed 0.0000 main-head drift.
    Injects spectral-norm-capped (||dW||_2 <= kappa) 4-regime HydraLoRA into top-4 interaction blocks.
    Before Phase-2 training, run `precompute_frozen_trunk_cache()` ONCE through Layer-0
    DifferentiablePinpointDigitizer + frozen lower 80% encoders to cache nominal H^(L0)(x^0) and
    nuisance-shifted H^(L0)(x^(+/-k)) (or frozen JVP tangents dH^(L0)/dnu_k), so Phase-2 steps
    call `forward_from_cached_trunk()` and never re-execute the frozen lower 80% encoders."""
    def __init__(
        self,
        frozen_stage1_model: nn.Module,
        *,
        rank: int = 16,
        max_spectral_norm: float = 0.25,
        n_top_blocks: int = 4,
    ) -> None: ...

    def forward(self, batch: Gen6ObservableBatch) -> dict[str, torch.Tensor]:
        """End-to-end inference path: main path uses frozen W0 under torch.no_grad() -> immutable
        logits7/probs4/v_pv/scale_pv; tail path adds zero-init spectral HydraLoRA delta ->
        s_np = s_tau.detach() + delta_phi."""
        ...

    def forward_from_cached_trunk(
        self,
        h_l0_nominal: torch.Tensor,           # (B, ..., d_fuse) cached frozen lower-80% trunk output
        s_tau_frozen: torch.Tensor,           # (B,) detached Stage-1 base logit
        regime_obs_id: torch.Tensor,          # (B,) int64
        h_l0_nuis_pm: torch.Tensor | None = None,  # (B, P_det, 2, ..., d_fuse) cached +/-nu_k inputs
    ) -> dict[str, torch.Tensor]:
        """Fast Phase-2 training entry: executes ONLY top-4 HydraLoRA interaction blocks + tail head,
        returning s_np (B,) and paired nuisance shifts delta_g_nuis (B, P_det) with <30% step overhead."""
        ...
```

---

## 3. PyTorch-Ready 损失函数、优化器与 WSD 调度规格

### 3.1 关键损失算子实现约束（零主机同步 + 严格数值稳定）

1. **`PrimaryFlooredEMAFAMO`（严格单次 `.backward()`，彻底替换 `PerBranchEMAGradCapper`）**：
   - 输入 4 组非负纯标量损失张量 `[L0_rnla, L1_ndive_vtx, L2_cal_kin, L3_lcag_topo]` 及对应有效样本计数 `n_valid (4,)`；
   - 维护 GPU buffers `ema_loss (4,)`（$\beta_L = 0.98$）、`ema_log_ratio (4,)`（$\beta_\delta = 0.90$）与对数权重 `xi (4,)`；
   - 主任务权重硬保底：$w_0 = 0.45 + 0.55 \cdot \text{Softmax}(\xi)_0$，$w_{k\ge 1} = 0.55 \cdot \text{Softmax}(\xi)_k$；
   - 总损失 $\mathcal{L}_{\text{tot}} = \sum_{k=0}^3 \frac{w_k}{\text{clamp\_min}(\bar{L}_k^{\text{detach}}, 10^{-4})} L_k$，全程用 `torch.where(n_valid >= 4, ...)` 更新 EMA，**严禁调用 `.item()` 或 `.any()`**。
2. **动态分段精确 `RN-LA`（Theorem 3.1 推广）**：
   - `logits7_train = logits7 + batch["rn_log_u7"]`（Stage 1A 全量 `2.55M` 稳态期 `rn_log_u7 == 0`；Stage 1B OOF 冷却期自动加载 `rn_log_u7_cool`），接 `menon_logit_adjusted_ce(..., marginal_7_to_4=True)` + `0.15 * symmetric_focus_process_ratio_loss` + `0.18 * charm_bce`（单位样本权重 `1.0`）。
3. **无偏 EMA-逆矩阵 `UnbinnedProfileINFERNOv2Loss`**：
   - 使用 4 观测域精确 2t 物理产额（`mc8588_exact`：$\sum_r S_r = 40.0$, $\sum_{r,c} B_{r,c} = 13,300.0$），绝对禁止跨层硬编码相同味占比；
   - **可微分布导数构造（连接成对扰动 $\Delta_k g_\phi(x_i)$ 到 `I_batch_fp64`）**：基于 `HTScoreBank` 锚定每个观测域 $r$ 的非空自适应软分位边界 $\{\tau_{r,b}\}_{b=0}^{B_r}$（强制每桶有效背景数 `min_bin_bg >= 25`），定义相邻箱共享边界带宽 $\Delta^{\text{edge}}_{r,b} = 0.65\min(\tau_{r,b}-\tau_{r,b-1},\,\tau_{r,b+1}-\tau_{r,b})$ 的严格伸缩平滑软分位核 $K_b(s_i) = \sigma\!\left(\frac{s_i-\tau_{r,b}}{\Delta^{\text{edge}}_{r,b}}\right) - \sigma\!\left(\frac{s_i-\tau_{r,b+1}}{\Delta^{\text{edge}}_{r,b+1}}\right)$（$\tau_{r,0}=-\infty,\ \tau_{r,B_r}=+\infty$，代数伸缩严格保证 $\sum_{b=0}^{B_r-1} K_b(s_i) \equiv 1$；实现中在等距分位映射坐标或 `Softmax` 归一形式下同时确保 $K_b(s_i)>0$），及其解析导数 $K'_b(s_i)=\partial K_b/\partial s_i$：
     - 标称软产额 $\bar{S}_{r,b} = \sum_{i\in\text{sig}\cap r} w_i^{\text{phys}} K_b(s_i)$、$\bar{B}_{r,b} = \sum_{i\in\text{bg}\cap r} w_i^{\text{phys}} K_b(s_i)$、$\bar{N}_{r,b} = \mu \bar{S}_{r,b} + \bar{B}_{r,b}$（信号导数 $J_{r,b,0}=\partial\bar{N}_{r,b}/\partial\mu = \bar{S}_{r,b}$）；
     - 由预缓存冻结主干前向顶层 4 块得到的成对打分偏移 $\Delta_k g_\phi(x_i) = \frac{1}{2}(g_\phi(x_i^{(+k)}) - g_\phi(x_i^{(-k)}))$（或等效 JVP $\partial g_\phi/\partial\nu_k$），按链式法则解析转化为软桶产额对冗余参数 $\nu_k$ 的精确可微导数（等价于平滑 KDE 连续性方程 $\partial_{\nu_k} p_r(s) = -\partial_s[p_r(s)\,\mathbb{E}[\Delta_k g_\phi|s]]$）：
       $$J_{r,b,k} = \frac{\partial \bar{N}_{r,b}}{\partial \nu_k} = \sum_{i \in r} w_i^{\text{phys}}\, K'_b(s_i)\, \Delta_k g_\phi(x_i) + \sum_{i \in r} \frac{\partial w_i^{\text{phys}}}{\partial \nu_k}\, K_b(s_i)$$
       （其中探测器形状冗余参数 $\partial w_i^{\text{phys}}/\partial\nu_k = 0$，截面/归一化冗余参数由 $\partial w_i^{\text{phys}}/\partial\nu_k$ 解析注入）；
     - 组装 `FP64` 批 Fisher 矩阵 `I_batch_fp64 = torch.einsum("rba,rb,rbc->ac", J_fp64, 1.0 / N_bar_fp64.clamp_min(1e-6), J_fp64)`；
   - 高斯先验单位阵 $\mathbf{I}_P$ 仅加于冗余参数子块 `I_batch_fp64[1:, 1:] += I_P`（绝不向 `[0,0]` 加人为阻尼）；
   - 维护冻结 `FP64` 指数移动平均矩阵 `I_bar_fp64 = 0.95 * I_bar_fp64 + 0.05 * I_batch_fp64.detach()`，利用无偏随机梯度恒等式避免 Jensen 求逆偏差：
     ```python
     # Exact unbiased stochastic gradient of [I^{-1}]_{0, 0}:
     # d/dphi [I^{-1}]_{00} = - [I_bar^{-1} (dI_batch / dphi) I_bar^{-1}]_{00}
     inv_col0 = torch.linalg.solve(I_bar_fp64, e0_fp64)      # (1 + P,) detached
     loss_inferno = -(inv_col0 @ I_batch_fp64 @ inv_col0)
     ```
   - 诊断断言：`z0_prof = 1.0 / sqrt(inv_col0[0]) <= sqrt(I_bar_fp64[0, 0]) + 1e-6`。
4. **HT 双带 `HTSOPAPAUCLoss` + `MartingaleTailGuardLoss`**：
   - $\beta \in \{0.001, 0.01\}$，权重 `(0.55, 0.45)`，为每个正例维护动态 `v_pos_state (N_pos_max, 2)`（$\gamma_s = 0.20$）与 `HT` 加权负例指数平滑风险；正例行索引 `pos_idx` **严格仅从仅限训练期的元数据字典 `train_meta["pos_idx"]` 传入损失函数，严禁出现在 `Gen6ObservableBatch` 中**（彻底维护 `Gate-A` 零真值泄漏契约）；
   - 鞅尾护栏对 5 背景过程施加 $(\hat{\mathbb{E}}[e^{\tilde{g}_c}] - 1)^2 + \eta_{\text{tail}} \hat{\mathbb{E}}[\text{ReLU}(\tilde{g}_c - 4.8)^2 e^{\tilde{g}_c/2}]$，直接消灭孤立高分背景事件引发的 `Gate 1/2` 爆炸。
5. **Phase-0C `ZeroLeakageSuperJEPALoss` & Phase-1 `DINOv3GramAnchorLoss`**：
   - `Regime-SIGReg`：对每个满足 $B_r \ge 8$ 的观测域采样 $K=64$ 个随机单位方向 $\mathbf{u}_k \in \mathbb{S}^{D-1}$，使用闭式高斯核解析展开 Epps-Pulley 距离（零数值积分）；
   - `DINOv3GramAnchorLoss`：仅施加在融合前归一化局部 token（`F_si`, `st_h`），防止微调洗刷亚毫米局部几何同时不束缚高层味分类线性界面。

### 3.2 统一优化器与 WSD 调度配置模板（`roadmap/gen6/configs/flagship_gen6_m_18m.yaml`）

```yaml
optimizer:
  type: hybrid_muon_adamw
  muon_group:
    # Apply Newton-Schulz orthogonalization ONLY to internal 2D hidden matrices
    filter: "ndim == 2 and min(shape) >= 64 and not any(k in name for k in ('embed','stem','logits7','proc5','charm','pv_head','sv_head','tail_head','lora'))"
    lr: 2.0e-3                # Moonlight RMS-consistent scale 0.2 * sqrt(max(m, n)) aligns LR to AdamW scale (~1.5e-3-3.0e-3)
    momentum: 0.95
    ns_steps: 5
    weight_decay: 3.0e-4
  adamw_group:
    lr: 1.5e-3
    betas: [0.9, 0.98]
    weight_decay: 2.0e-4
    llrd_decay: 0.85          # gentle LLRD (never 0.78 which starved S328 sensors)
    cal_desat_lr_mult: 0.25   # warm-started DAMPEDesat co-adaptation
  grad_clip_norm: 5.0

schedule_wsd:
  phase1a_stable:
    dataset: "gen6_train_full_2p55m"   # w_HT == 1.0, rn_log_u7 == 0.0
    epochs: 5                          # 12.74M exposures, Kish N_eff = 2.55M
    warmup_frac: 0.05
    lr_mode: "constant_after_warmup"
    save_stable_ckpt: true             # reusable branch-off checkpoint
  phase1b_cooldown:
    dataset: "gen6_oof_800k_k5"        # 100% F30/Interm/tau + K=5 OOF Top-15% bg (0.0% overlap)
    epochs: 4                          # 3.20M exposures with piecewise-exact rn_log_u7_cool
    decay_shape: "cosine_to_0p02"
    enable_late_physics_sam: true
    sam_start_frac: 0.85               # last 15% cooldown steps only (+15% amortized cost)
    sam_rho: 0.05
    ema_weights_last_epochs: 2
```

---

## 4. 高吞吐数据管线、硬件精度路由与 `Gen6SealAuditGuard`

### 4.1 解除 GPU 饥饿的四项工程改造（实测目标：从 `245 evt/s` 提至 `~900–1,200 evt/s`）

1. **分片零拷贝 `mmap` CSR 存储**：将 `Gen6-Train (r=0..9, 2.55M)` 与 `Gen6-Pure-SSL (r=14, 252k)` 按 `r_mod20` 组织为 10+1 个未压缩 `numpy.memmap` 分片目录，消除单文件 `.npz` zlib CPU 解压瓶颈，单进程峰值 RSS 严格 `< 3.5 GB`。
2. **GPU 端向量化 CSR 散射 + `pin_memory=True` + 8 档静态桶**：
   - CPU 预取池（4 线程匹配 HTCondor CPU 配额）仅做连续内存切片、将 `pix_*` 零填充至 **8 档静态长度桶** `{128, 256, 512, 768, 1024, 1536, 2048, 4096}`（杜绝 `torch.compile` 动态形状重编译风暴），并将紧凑 1D `bar_*` CSR 写入 `pin_memory=True` 缓冲；
   - GPU 端异步 `non_blocking=True` DMA 拷贝后，单次向量化 `scatter_` 构造 `(B, 2, 54, 40)` 网格（PCIe 带宽开销降 **`3.4×`**）。
3. **严格 $K=5$ `chunk_id` 模折块外（Out-of-Fold）硬负挖掘 CLI**：
   - 将 `r_mod20 in 0..9` 划分为 5 个互斥折 `{0,1}, {2,3}, {4,5}, {6,7}, {8,9}`；每折用其余 4 折训练轻量 `Gen6-S (8M)` 评分器，严格只对折外 1 折打分，写入 `gen6_oof_scores.parquet` 前强制断言：
     `assert len(set(train_chunks_k) & set(pred_chunks_k)) == 0`
     并校验样本内/样本外 `Top-5%` 分位数 KS 检验（根治 `01` 审计查明的 `-12.1%` 样本内硬负偏置）。
4. **全硬件精度守卫与分层 `torch.compile`**：
   ```python
   def select_gen6_amp_dtype(device: torch.device) -> torch.dtype | None:
       if device.type != "cuda":
           return None
       # Critical fix: forbid software-emulated bf16 on Turing Tesla T4 (sm_75)!
       if torch.cuda.is_bf16_supported(including_emulation=False):
           return torch.bfloat16       # H100, A100, L40S, MI250+
       return torch.float16            # Tesla T4 (sm_75 FP16 Tensor Cores), MI100
   ```
   - `torch.backends.cuda.matmul.allow_tf32 = True`（A100/H100 加速 `fp32` 投影层）；主干编码器采用 `torch.compile(mode="reduce-overhead", fullgraph=False)`；`NDIVE-Billoir` (`fp64`)、`MCS-UOT` (`fp32` 对数域 Sinkhorn)、光锥 `Cl(1,3)` (`fp32`) 与 `Unbinned-INFERNO-v2` (`fp64`) 使用 `@torch.compiler.disable` 或局部 `autocast(enabled=False)` 锁定精确数值语义。

### 4.2 `Gen6SealAuditGuard` 运行时内核级封存守卫

`src/analysis/flavour/gen6/seal_and_governance.py` 拦截所有文件读取系统调用并强制执行四级红线：
- **永久绝对阻断（无任何 CLI 解锁开关）**：`r_mod20 >= 16`（`Cal-A`, `Cut-B`, `Confirm`, `shards/100..149`, `sealed_truth_meta/`）；
- **已消费退役阻断**：`r_mod20 == 15`（`dev_holdout_csr.npz`, `dev_holdout_index.parquet`）默认阻断，禁止用于任何 Gen6 HPO/筛选/校准；
- **洁净内部盲测锁定**：**`Gen6-Holdout-Int`（`r_mod20 == 12` 剔除 `2,000` 例 `is_legacy_tune_screen` 后的 `250,000` 例，`chmod 0444`）** 与备用 **`Gen6-Reserve-Holdout`（`r_mod20 == 13` 剔除 `6,000` 例 `is_legacy_tune6k`）** 默认阻断，仅在终版评估脚本显式传入 `--authorize-gen6-holdout-r12` 且校验 Git SHA + 冻结清单 SHA-256 全部通过后方可单次只读打开；
- **无真值域约束**：`Gen6-Pure-SSL (r_mod20 == 14)` 强制校验 `truth_columns_count == 0`，仅允许进入自监督分支。

---

## 5. 自动化测试套件规范（`tests/test_gen6_*.py`）

运行命令：`poetry run python -m unittest discover -s tests -p "test_gen6_*.py"`（全部套件在 CPU 或单张 T4 上 `< 90 s` 完成，使用合成微批 `B=4..16`，零触碰封存数据）。

| 测试文件 | 必测用例列表 | 精确通过断言 |
| :--- | :--- | :--- |
| **`test_gen6_unit_and_shapes.py`** | `test_all_branch_toggles_forward_backward`<br/>`test_tier_param_budgets`<br/>`test_zero_batchnorm_and_zero_item_sync` | 遍历 `Gen6Config` 全部 10 个正交因果分支（12 个配置字段）组合验证 `forward/backward` 梯度有限且无死参数；校验 `S/M/L` 参数量落在 `8.0±0.6M / 18.5±1.0M / 32.0±1.5M`；静态钩子审计确认 0 `BatchNorm` 且前向/训练步 `.item()`/`.any()` 同步次数 `== 0`。 |
| **`test_gen6_truth_leakage.py`** | `test_gate_a_exact_zero_diff`<br/>`test_sct_smearing_and_dedup_active`<br/>`test_no_double_sipm_saturation_on_48a9e3d`<br/>`test_gen6_seal_guard_blocks_all_forbidden` | (1) 随机篡改全部真值键与 `rn_log_u7`，断言推理输出最大绝对差 **`== 0.0`**；(2) 验证开启 `enforce_sct_smearing` 后谱仪误差精确匹配 `0.58 / 0.017 mm`、`0.1 mm` 内重复击中被合并，且 NOMAD 中 `(pmu_x, pmu_y)` 非零；(3) 对 `mc_provenance_id=1` 输入 `14,350 PE`，断言不发生二次饱和压低至 `9,102 PE`；(4) 验证 `Gen6SealAuditGuard` 阻断 `r=12, 13, 15, 16..19` 全部越权路径。 |
| **`test_gen6_masking_leakage.py`** | `test_superjepa_online_recompute_zero_leak`<br/>`test_lupi_cal_only_student_zero_si_leak` | (1) 对给定掩码 $M$，大幅篡改被遮蔽区域 $\bar{M}$ 的硅坐标/电荷与闪烁体能量（`×100` 或置乱），断言上下文编码器输出 `f_theta(Pi_M(X))`（含在线重算的 `v_anchor_mm`, `o_route`, `n_kept`）逐位差 **`max_abs_diff == 0.0`**；(2) 随机篡改全部 `pix_*` 后，断言 `LUPI` 纯量能器学生流输出逐位差 **`== 0.0`**。 |
| **`test_gen6_numerical_stability.py`** | `test_ndive_collinear_1tev_fp64_finite`<br/>`test_mcs_uot_log_domain_conservation`<br/>`test_inferno_schur_inequality_and_no_empty_bins`<br/>`test_hydralora_spectral_norm_cap`<br/>`test_cl13_lightcone_fp32_no_cancellation`<br/>`test_pixdark_16489_cluster_preservation` | (1) `< 0.5 mrad` 共线 `2 TeV` 径迹束下 `NDIVE-Billoir` 前/反向梯度 100% 有限；(2) `MCS-UOT` 在 $d_{\text{MCS}}^2 = 10^6$ 下零下溢且 $\max|\sum_e \mathcal{I}_{ve} - 1| < 10^{-6}$；(3) `Unbinned-INFERNO-v2` 严格满足 **`z0_prof <= z0_stat + 1e-6`** 且无偏梯度与有限差分误差 `< 1e-3`；(4) `SpectralTailHydraLoRA` 真实最大奇异值 $\sigma_{\max}(\Delta W) \le \kappa_l + 10^{-4}$；(5) `3 TeV` 粒子光锥 `Cl(1,3)` $p^2 = m^2$ 相对误差 `< 1e-4`；(6) 注入真实 **`16,489` 个 `0.125 MIP` 暗像素**，真实 `1.0 MIP` 信号簇保留率 **`> 99.5%`**。 |
| **`test_gen6_statistical_contracts.py`** | `test_rn_la_piecewise_fixed_point_invariance`<br/>`test_k5_oof_zero_overlap_assertion`<br/>`test_stage2_zero_main_head_drift`<br/>`test_single_event_iid_invariance` | (1) 合成分布验证从 `w_HT=1.0` 切至 OOF 冷却 + `rn_log_u7_cool` 后最优后验不动点偏差 `< 1e-3`；(2) 验证 $K=5$ 折外索引交集为空；(3) 对 `SpectralTailHydraLoRAWrapper` 优化 20 步后，断言 `logits7, probs4, v_pv_mm, scale_pv_mm` 相对 Stage-1 变化严格为 **`0.0`**；(4) 单事例前向 vs 批内随机混入 15 例其他事件的输出差 **`<= 1e-5`**。 |

---

## 6. 实验日志、可复现性与 Git 治理标准

1. **统一实验 JSON 契约（`/eos/home-x/xcheng/FASER/Pinpoint/results/gen6/<stage>/<run_tag>.json`）**：
   - 必填审计元信息：`git_commit`, `git_dirty`, `config_sha256`, `pretrain_seed`, `finetune_seed`, `gpu_name`, `amp_dtype`, `n_params`, `gflops_per_event`（`FlopCounterMode` 实测）, `peak_vram_mb`, `throughput_evt_s`, `wall_time_s`, `seal_violations == 0`, `gate_a_diff == 0.0`, `iid_max_diff`, `stage2_main_head_drift == 0.0`, `oof_overlap_count == 0`；
   - 必填统计评估：`Gen6-Val-Dev` 全 7 组记分卡 + 配对 McNemar（`1%/0.1% FPR`）、配对 DeLong（`W184 Charm AUROC`）与 `chunk_id` 块自助法（`B=2000`）95% CI，以及 `StressGen6-Realistic`（真 `16,489` 暗噪 + `17/580 μm` SCT + 非对称 Birks + Rényi 时间）报告。
2. **EOS 空间与产物约束**：仅保留最终模型检查点（`.pt`）、紧凑 `float32` 评估预测（`.npz`）与合并 JSON，不保留中间激活或冗余分片日志；提交脚本精简存于 `~/condor/Pinpoint/gen6/`，提交前按 `AGENTS.md` 检查可用 schedd 负载并记录选择依据。
3. **阶段报告与 Angular Conventional Commits**：每完成一个阶段先在 `workbook/` 写中文 Markdown 报告 `YYYY-MM-DD_stageNNN_gen6_<topic>.md`，再与代码/配置/测试同步提交：
   - `fix(gen6-data): guard 48a9e3d double saturation, apply 17/580um SCT smear, export pix_parent_tid`
   - `feat(gen6-engine): add single-backward EMA-FAMO, Muon-WSD trainer and GPU CSR scatter`
   - `feat(gen6-arch): implement MCS-HGPF-UOT particle association and FP64 NDIVE-Billoir`
   - `feat(gen6-tail): add zero-drift SpectralTailHydraLoRA and Unbinned-Profile-INFERNO-v2`
   - `test(gen6): add truth-leakage, masking-invariance, stability and RN-LA contract suites`
   - `docs(workbook): record stageNNN gen6 pilot validation and IsoFLOP scaling results`
