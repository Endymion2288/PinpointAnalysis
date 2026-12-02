# Pinpoint-Gen6 面向编码代理的工程实现技术设计

- **文档定位**：Pinpoint-Gen6 研究蓝图 Deliverable 7（可直接交付 Coding Agents 实施的软件工程、接口、数据管线、自动化测试与治理规范）。
- **关联文档**：
  - **第一优先级全像素专项蓝图与训练前审计宪章**：[08_full_pixel_resolution_study.md](08_full_pixel_resolution_study.md)
  - 架构设计源头：[04_proposed_gen6_architecture.md](04_proposed_gen6_architecture.md)
  - 源码、文献与研究提案：[01_current_architecture_and_bottleneck_audit.md](01_current_architecture_and_bottleneck_audit.md)、[02_comprehensive_literature_review.md](02_comprehensive_literature_review.md)、[03_candidate_research_proposals.md](03_candidate_research_proposals.md)
  - 实验与发表路线：[05_controlled_experimental_roadmap.md](05_controlled_experimental_roadmap.md)、[06_prioritisation_and_publication_strategy.md](06_prioritisation_and_publication_strategy.md)
- **仓库合规硬约束（`AGENTS.md`）**：
  - 严禁破坏 `src/analysis/flavour/gen5/` 已冻结的 Stage 336/337 复现链；所有上游修复必须采用向后兼容的显式开关，全部 Gen6 新实现统一置于 **`src/analysis/flavour/gen6/`**、配置文件置于 **`roadmap/gen6/configs/`**、单元测试置于 **`tests/test_gen6_*.py`**。
  - Python 3.12，4 空格缩进，`snake_case` 函数/模块，`PascalCase` 类，大写常量，`analysis.*` 绝对导入；所有运行产物、日志与模型权重写入 `/eos/home-x/xcheng/FASER/Pinpoint/results/gen6/`，提交脚本置于 `~/condor/Pinpoint/gen6/`；禁止将大文件或 checkpoint 纳入 Git。

---

## 0. 强制性训练前独立子代理逐行代码与物理审计门禁（`Gate-0 / G1–G7`，硬阻断）

> **不可逾越的工程铁律（Hard Pre-Training Launch Blocker）**：
> **严禁在未通过 `Gate-0` 全量逐行审计之前启动任何训练作业（含 Phase-0C、Phase-1、Phase-2、单因子 Pilot 或 HTCondor / Kubeflow 批量提交）。**
> 1. **全新独立子代理（Fresh Subagent）逐行通读**：每一个新增或修改的源文件（C++ 提取器、Python 数据加载器、PyTorch 编码器/融合/顶点/损失/训练/评估脚本与 YAML 配置）必须由一个**零共享实现上下文的全新独立子代理**，从 **第 1 行逐行通读至 EOF**（严禁跳读、严禁轻信注释/docstring/实现者总结）；
> 2. **逐字物理与源码源头核验**：审计子代理必须直接打开并逐字交叉比对官方 **`Pinpoint_G4`** 源码（`/eos/home-x/xcheng/FASER/Pinpoint/Pinpoint_G4` 中的 `geom.mac`, `DetectorConstruction.cc/hh`, `PixelSD.cc`, `AnalysisManager.cc`）、官方样本生产管线及同仓兄弟模块；
> 3. **自动化单元测试是必要条件，但绝非充分条件**：Gen5 中全部隐蔽灾难（`max_pix=2048` 静默腰斩、`geometry_p0:455` `det_w/nx` `+9.6/+11.2 μm` 漂移、`150 μm` Billoir 硬地板、`p=8 GeV` 宽窗、`Stream B` `9.748 mm` 1D 混池、`48a9e3d` 二次饱和与离线二次 ENC、`NOMAD` 读错 `spec_feat` 归零 3D `pmu_xy`、`e2_interm [:18]` 失明、`T4` 软件模拟 BF16）均曾通过基础 shape/smoke 检查。只有 **全部 6 套 `tests/test_gen6_*.py` 绿灯 + 全新独立子代理逐行签署下表 `G1–G7` 且未决阻塞项 `== 0`**，方可生成 `pre_train_audit_signoff.json` 并放行训练。

| 门禁 | 独立子代理逐行必查项（Line 1 → EOF） | 强制通过阈值（零豁免） |
| :---: | :--- | :--- |
| **`G1`** | 节距严格锁死 `0.020800 × 0.022800 mm`（无 `det_w/nx`）；Provenance 门控 Z 修正、单次 SiPM 饱和、**单次像素 ENC 守卫（`mc_provenance_id == 1` 时跳过 `fast_rdf_extractor.hpp:1160` 离线二次 `10 e-` ENC）** 与 `sim_diffusion_um` 单次 `erf` 扩散；`17/580 μm` SCT 涂抹 + `0.1 mm` 去重 + 非零 3D `pmu_xyz`。 | 边缘坐标误差 `== 0.00 μm`；零二次饱和/二次扩散/二次 ENC |
| **`G2`** | 全链路（C++ → `mmap` → `DataLoader` → `Encoder`）零隐蔽截断（无 `[:2048]`, `[:4096]`, `384`, `64/plane`, `256+256`, `top_k=20`）；对 `48a9e3d` 全部 **`16,489` 个无噪 `0.000360 MeV (0.1169 MIP)` 原始暗像素**（及旧版双 ENC `~8,245` 模式）执行注入压力测试。 | `<=35k` 簇截断率 `== 0.00%`；暗噪下真 $\tau$ 簇保留 `> 99.5%` |
| **`G3`** | 无 `>100 μm` 硅栅格（废 `2 mm` FISTA）、无 1D 混池（废 `9.75 mm` Stream B）、无 `p=8 GeV` 写死窗、无 `>20 μm` 人工方差地板（废 `150 μm` Billoir）；零单平面 `10 μm` 薄硅测角头。 | 合成 `100 GeV` 单迹 2 平面 $\sigma_{d_0} < 12.0\,\mu\text{m}$；`0` 单层测角头 |
| **`G4`** | `Gen6ObservableBatch` 与 `forward()` 零读真值键/`rn_log_u7`/`pos_idx`；`SRD-PixelJEPA` 遮蔽层在线重算锚点与路由；`LUPI` 学生流物理剥离全部硅输入。 | `Gate-A == 0.0`；掩码篡改差 `== 0.0`；`LUPI` 差 `== 0.0` |
| **`G5`** | `Gen6SealAuditGuard` 硬锁 `r>=16, r==15, r==12\Tune2k, r==13\Tune6k` 及 `r==14` 零真值列；$K=5$ OOF 折交集为空；0 `BatchNorm`、0 跨样本归一化。 | `seal_violations == 0`；`oof_overlap == 0`；`i.i.d. <= 1e-5` |
| **`G6`** | `is_bf16_supported(including_emulation=False)`；`NDIVE-v2`/`Kink`/`DCA`/`INFERNO-v2` 锁 `FP64`，Sinkhorn/光锥 `Cl(1,3)` 锁 `FP32`；训练步 `.item()`/`.any()` `== 0`；真实小样本 20 步过拟合检验。 | 同步次数 `== 0`；无常数预测/死梯度；Stage-2 主漂移 `== 0.0` |
| **`G7`** | `FlopCounterMode` 实测 GFLOPs、峰值 VRAM（`< 10 GB` 适配 `MIG 1g.12gb`）、实测吞吐与 `StressGen6-Realistic`；独立子代理记录 `git_sha`、已审计文件与行范围并落盘签署清单。 | `gate0_open_blockers == 0` 后解锁训练提交 |

---

## 1. 精确文件映射表（上游兼容补丁 + Gen6 模块树）

### 1.1 上游 C++ / Python 物理与硬件修复清单（保留 Gen5 默认兼容）

| 现有文件与精确行号 | 变更性质 | 编码代理精确实施指令 |
| :--- | :---: | :--- |
| `src/analysis/flavour/gen5/geometry_p0.py:94-103, 455-456` | **关键 Bug 修复 + 增量导出** | 1. **修复 `L455-456` 边缘漂移 Bug**：新增并强制导出精确硬件节距常量 `PITCH_X_MM = 0.020800`、`PITCH_Y_MM = 0.022800`（对齐 `Pinpoint_G4:DetectorConstruction.cc:949-959` 与 `geom.mac:14-15`，彻底废除 `det_w / nx = 0.020800751`、`det_h / ny = 0.022801303` 造成的 `+9.60/+11.20 μm` 边缘线性漂移）；<br/>2. 新增 `load_material_budget_table_72() -> np.ndarray`（`(72, 3)`：`[dz_mm, delta_x0, delta_lambda_i]`）、**105 薄片精确层叠积分表 `load_exact_slab_stack_105()`**（供去地板 `NDIVE-Billoir-v2` 精确计算 $J_{\text{stack}}$ 与周期材料密度 $\rho_{\text{nuc}}(z)$）及 `get_w_radlen_cum_mm()`。 |
| `src/analysis/flavour/gen5/fast_rdf_extractor.hpp:327-465, 1027, 1142-1236, 1278-1360` | **R3 无损扩展 + 兼容开关** | 1. 新增 `bool input_already_saturated = false`（按 provenance 跳过 `48a9e3d` `L1027` 二次 SiPM 饱和）、**`bool input_already_has_enc = false`（`mc_provenance_id == 1` 时跳过 `L1160` 离线二次 `10 e-` ENC，避免将 `PixelSD.cc:191-224` 原样落盘的 `16,489` 个精确 `0.000360 MeV = 0.1169 MIP` 无噪暗像素错误二次加噪截半为 `~8,245`）** 及只读标量 `float sim_diffusion_um`（`dbbdb51=0.0f`, `48a9e3d=3.0f`，供 `DiffSensor` 防二次扩散）；<br/>2. 新增 `bool export_r3_uncapped = true` 模式：**彻底解除 `N_MAX_CLUSTERS = 4096` 硬上限**（保留单事例全部 `<=35,000+` 簇跨 15 层），可选开启 `edep > 0.22 MIP \|\| n_pix >= 2` 磁盘暗噪安全保护（或保留全过阈击中供 `EDmamba` Stage-0 训练）；<br/>3. 写出精确 **`14 B/cl`** **`R3` 双表**：簇主表（`plane u8 [1B], peak_col u16 [2B], peak_row u16 [2B], dc_box u8 [1B], dr_box u8 [1B], emax_q u8 [1B], sig_c_q u8 [1B], sig_r_q u8 [1B], sig_cr_q u8 [1B], n_pix_peaks u8 [1B: 低 5 bit 存 min(n_pix,31), 高 3 bit 存 min(n_peaks,7)], edep_mip f16 [2B]`，精确合计 `1+2+2+1+1+1+1+1+1+1+2 = 14 B/cl`）+ 仅针对 `n_pix >= 2` 簇的变长原始像素副表 `raw_subpix_rcq (Δcol i8, Δrow i8, q_mip f16)`；**盘上严禁存簇级 `cl_raw_ptr (i64)`（可省 `8.89 GB`！），仅落盘事例级偏移指针 `ev_raw_ptr (i64)`（全量 `2.55M` 仅 `0.02 GB`），加载批内由 `cumsum(where(n_pix>=2, n_pix, 0))` 即时推导 `cl_raw_ptr`**；<br/>4. 同步导出 `pix_parent_tid (int32)`、`pix_parent_pdg (int16)` 与磁谱仪 `0.1 mm` 同站去重。 |
| `src/analysis/flavour/gen5/build_csr_cache_rdf.py:445-554, 682-685` | **R3 mmap 扩展** | 1. 新增写出 `R3` 无损双表键（`cl_plane, cl_peak_col, cl_peak_row, cl_morph_feat, batch_cl_ptr, raw_subpix_rcq, ev_raw_ptr, sim_diffusion_um, mc_provenance_id`）及 `pix_parent_tid, pix_parent_pdg, sig44_label`；<br/>2. 新增 `--format mmap_dir` 模式，按 `r_mod20` 写出 10+1 个零压缩 `numpy.memmap` 分片目录（全量 `2.55M` `R3` 纯 obs 仅占 **`16.41–24.57 GB`** [含真值 **`21.96–30.12 GB`**]，活性 `F30+Interm` `R3` 纯 obs 仅 **`2.30–3.44 GB`** [含真值 `3.07–4.22 GB`]；对照 `R1` 纯原像素 `8.32–12.67 GB` obs）。 |
| `src/analysis/flavour/gen5/fast_csr_loader.py:400,527`, `common_phase2.py:1026`, `rn_la_and_stage2.py:1144`, `train_phase5_800k.py:587`, `mine_train400k_ht.py:140` | **静默截断核查与隔离** | Gen5 冻结文件保持原状不破坏复现；Gen6 全新 `data_pipeline.py` **严格禁止任何 `max_pix = 2048` / `256` 切片**，改用无截断 `varlen` 变长打包（断言 `truncation_count == 0` 覆盖至 `35,000+` 簇与全部 `Plane 0..14`）。 |
| `src/analysis/flavour/gen5/phase1_multimodal_3d.py:1114` + `nsbi_phase5_closure.py:3550`, `mine_train400k_ht.py:340`, `run_phase1_e1_ladder.py:540` | **AMP Bug 修复** | 将全部 4 处 `torch.cuda.is_bf16_supported()` 统一修正为 `torch.cuda.is_bf16_supported(including_emulation=False)`，根除 Tesla T4 (`sm_75`) 误启软件模拟 BF16（恢复硬件 FP16 Tensor Core）。 |

### 1.2 新建 `src/analysis/flavour/gen6/` 与 `tests/` 完整目录树

```text
src/analysis/flavour/gen6/
├── __init__.py
├── config.py                      # Gen6Config / Tier 预设 / 14 正交因果分支 (16 配置字段, 含 Priority-#1 P0-A/B/C/D)
├── seal_and_governance.py         # Gen6SealAuditGuard (强阻断 r>=16, r==15, r==12\Tune2k, r==13\Tune6k) + Gate-0 签署校验器
├── digitizer_and_stress.py        # DifferentiablePinpointDigitizer + DiffCMOSSensorAugmentor (sim_diffusion_um 守卫) + StressGen6-Realistic
├── data_pipeline.py               # Gen6MmapR3Dataset (无截断 R3 双表 varlen 打包, 0% 截断) + GPU CSR 散射 + Pure-SSL 混批 + K=5 OOF CLI
├── encoders/
│   ├── __init__.py
│   ├── silicon_fullpix.py         # Priority-#1 Engine 0: PinpointEDmambaGate (86.4K) + SmartPixStampNet (7x7 MDN, 0 测角头) + PAFlatFormer (4D-nD-RoPE) + RayShearedFovealDeepCore (4x6x64x64) + TripletKinkGNN + Floorless FP64 NDIVEBilloirV2 + IPTSpecCollimator
│   ├── silicon.py                 # 质心对照分支 (Branch C1): CoincidencePTv3Encoder + MaskFormerTrackVtxDecoder + BremMoliereKalmanNet
│   ├── calorimeter.py             # CleanDAMPEDesat (无 f_late, 真 3D pmu_xyz) + MaskedRMSNormStereoNexus (全 54 站 + 64 子簇) + TransportHydraCalEncoder + CalMicroTopologyPredictor (24K LUPI)
│   └── spectrometer.py            # CleanSmearedSpectrometerEncoder (10 清洁特征, 0 死零列)
├── fusion/
│   ├── __init__.py
│   ├── mcs_hgpf_uot.py            # Split-MCS-HGPF-UOT (能量自适应 Highland 锥 + 5 步 FP32 对数域半松弛含汇点 Sinkhorn + 2xMIP 早期转换标记) + PID [Shared||Unique]
│   ├── varsurprise_lupi.py        # 3-Mode M3-VarJEPA 8D 意外度 + Full-Pixel (Si+Cal -> ScintOnly) 前景特权蒸馏 LUPI
│   └── topodecay.py               # 单次 FP64 64x64 DCA + MIParT / 光锥 FP32 Broken-Cl(1,3)-GATr + Ultrametric True-LCAG + Topographs + CleanFastMTT-v2 + Anti-Drowning
├── heads/
│   ├── __init__.py
│   ├── ple_film_heads.py          # ObservableFiLM + 2 层 3 簇 TaskPLE + 不可变 Stage-1 主头 (无 sally_head)
│   ├── taushell_fmpe.py           # 5D 质量壳 OT-CFM 逆运动学后验头 (6 步中点雅可比迹 / 1 步蒸馏)
│   └── tail_hydralora.py          # 主任务 0.0000 漂移 SpectralTailHydraLoRAWrapper (r=16, ||dW||_2 <= kappa)
├── models/
│   ├── __init__.py
│   └── unified_gen6.py            # PinpointGen6UnifiedNet 顶层组装 (Engine 0 + Engines I-III) 与严格 Gate-A 断言
├── losses_and_opt.py              # PrimaryFlooredEMAFAMO, Muon+AdamW(LLRD), WSD+PhysicsSAM, DINOv3GramAnchor, CrossPlaneSRD/PixelJEPA, PermMDN, HTSOPAPAUCLoss, MartingaleTailGuard, UnbinnedProfileINFERNOv2
├── pretrain_phase0c.py            # Phase-0C SRD-PixelJEPA + Pinpoint-SuperJEPA (100% Engine 0 预训练 + 零泄漏在线重算 + 分域 SIGReg + Tobit + Sophon-44) CLI
├── train_phase1_wsd.py            # Phase-1 全量 2.55M WSD 流式 + DiffSensor 共训 + K=5 OOF 动态 RN-LA 冷却 + Greedy Soup CLI
├── train_phase2_tail.py           # Phase-2 零漂移 Tail-HydraLoRA + Unbinned INFERNO-v2 + Support-Damped CARL & NSBI 闭合 CLI
└── eval_and_profile.py            # 统一记分卡 (McNemar/DeLong/chunk-bootstrap CI/FlopCounterMode/VRAM/吞吐) + Freeze Manifest 生成器

roadmap/gen6/configs/
├── p0_clean_8m.yaml               # Stage G6-0 清洁高速基线 (已修节距/截断/双饱和/SCT)
├── pilot_p0a_foveapix_split.yaml  # Priority-#1 单因子 Pilot: Branch P0-A
├── pilot_p0b_floorless_kink.yaml  # Priority-#1 单因子 Pilot: Branch P0-B
├── pilot_p0c_edmamba_pixjepa.yaml # Priority-#1 单因子 Pilot: Branch P0-C
├── pilot_p0d_diffsensor_uot.yaml  # Priority-#1 单因子 Pilot: Branch P0-D
├── pilot_a_superjepa.yaml         # 单因子 Pilot: Branch A
├── pilot_b1_mcs_uot.yaml          # 单因子 Pilot: Branch B1
├── pilot_b2_varsurprise.yaml      # 单因子 Pilot: Branch B2
├── pilot_c1_maskndive.yaml        # 质心对照 Pilot: Branch C1
├── pilot_c2_topodecay.yaml        # 单因子 Pilot: Branch C2
├── pilot_d1_ple_famo_muon.yaml    # 单因子 Pilot: Branch D1
├── pilot_d2_hydralora_inferno.yaml# 单因子 Pilot: Branch D2
├── pilot_beyond_1_2_3.yaml        # 单因子 Pilot: Beyond-1/2/3
└── flagship_gen6_m_fullpix.yaml   # 主力全像素旗舰配置 (Engine 0 + Engines I-III, ~21.5M)

tests/
├── test_gen6_unit_and_shapes.py
├── test_gen6_truth_leakage.py
├── test_gen6_masking_leakage.py
├── test_gen6_numerical_stability.py
├── test_gen6_statistical_contracts.py
└── test_gen6_full_pixel_resolution.py   # 第 6 套专项测试：全像素节距/零截断/去地板IP/暗噪/防二次扩散/零单层测角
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
    """Single source of truth for PinpointGen6UnifiedNet architecture & 14 causal branches."""

    tier: Literal["small_8m_centroid", "small_11m_fullpix", "medium_21m_fullpix", "large_35m_fullpix"] = (
        "medium_21m_fullpix"
    )
    d_si: int = 192
    d_cal: int = 192
    d_fuse: int = 384
    n_trk_slots: int = 64             # 64 shared-hit Sigmoid slots (48 in centroid fallback)
    n_vtx_slots: int = 9              # [0:PV, 1..5:multi-SV, 6..8:1p-Kink; W-int flagged per-slot via material head]
    n_cal_subclusters: int = 64       # <=64 3D sub-showers across ALL 54 stations
    n_spec_slots: int = 8
    n_particle_slots: int = 64        # +1 dustbin sink inside Split-MCS-HGPF-UOT

    # Mandatory Gen6-P0 clean physics guards (must stay True in all Gen6 experiments)
    enable_p0_clean_fixes: bool = True
    pitch_x_mm: float = 0.020800              # Exact Pinpoint_G4 geom.mac:15 (fixes +9.60 um drift)
    pitch_y_mm: float = 0.022800              # Exact Pinpoint_G4 geom.mac:14 (fixes +11.20 um drift)
    ndive_sigma_reg_min_mm: float = 0.0025    # 2.5 um floor (60x below legacy 150 um Billoir floor)
    enforce_sct_smearing: bool = True         # sigma_x=0.58 mm, sigma_y=0.017 mm + 0.1 mm dedup
    enable_renyi_time_cleanse: bool = True    # eliminates dbbdb51 track-multiplicity f_late artifact
    dark_safe_mip_thr: float = 0.24           # fallback gate when EDmamba is disabled

    # 14 orthogonal causal branches (16 config fields: Priority-#1 Engine 0 has 4 branches P0-A/B/C/D;
    # Beyond-3 has 2 sub-flags cal_backbone + decay_equiv; Branch D1 pairs mtl_head_mode + optimizer)
    fullpix_encoder_mode: Literal["centroid_only", "foveapix_splitnet"] = "foveapix_splitnet"
    vertex_kink_mode: Literal["legacy_billoir_150um", "ptv3_maskndive", "floorless_triplet_ndive2"] = (
        "floorless_triplet_ndive2"
    )
    pixel_denoise_ssl_mode: Literal["static_mip_gate", "edmamba_srd_pixjepa"] = "edmamba_srd_pixjepa"
    enable_diffsensor_fullpix_bridge: bool = True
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
    """Strict pure-observable input contract (ZERO truth keys, rn_log_u7, or pos_idx allowed in forward())."""
    # Compact GPU CSR calorimeter inputs (unpacked on-device via vectorized scatter_)
    bar_pe_sat: torch.Tensor          # (N_bars_tot,) float32 [PE, single-sat <=14400]
    bar_time_ns: torch.Tensor         # (N_bars_tot,) float32 [ns]
    bar_station: torch.Tensor         # (N_bars_tot,) uint8   [0..53]
    bar_view_idx: torch.Tensor        # (N_bars_tot,) uint8   [view*40 + bar_idx]
    bar_cu_seqlens: torch.Tensor      # (B+1,)        int32
    # Priority-#1 Lossless R3 Dual-Table Silicon Inputs (0.00% truncation up to 35,000+ clusters, ALL 15 planes)
    cl_plane: torch.Tensor            # (N_tot_cl,)   uint8   [0..14: 6 Front + 6 Interm + 3 IPT]
    cl_peak_col: torch.Tensor         # (N_tot_cl,)   uint16  [0..12787 @ exact 0.020800 mm]
    cl_peak_row: torch.Tensor         # (N_tot_cl,)   uint16  [0..8595  @ exact 0.022800 mm]
    cl_morph_feat: torch.Tensor       # (N_tot_cl, 8) float32 [dc_box,dr_box,sig_c,sig_r,sig_cr,edep_mip,emax_frac,n_pix_peaks]
    batch_cl_ptr: torch.Tensor        # (N_act+1,)    int64   [uncapped varlen CSR pointer]
    raw_subpix_rcq: torch.Tensor      # (N_mpix, 3)   float32 [(dcol, drow, q_mip) ONLY for n_pix>=2 clusters]
    ev_raw_ptr: torch.Tensor          # (N_act+1,)    int64   [on-disk event offset (0.02 GB); cl_raw_ptr derived per-batch via cumsum(where(n_pix>=2, n_pix, 0))]
    sim_diffusion_um: torch.Tensor    # (B,)          float32 [0.0 for dbbdb51, 3.0 for 48a9e3d; guards DiffSensor]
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
    full 16,489-hit Poisson PixDark + asymmetric e/h Birks."""
    def forward(
        self,
        batch: Gen6ObservableBatch,
        nu_det: torch.Tensor | None = None,   # (B, 6) [birks, eh, escale, tts, dark, sct]
        *,
        eval_canonical: bool = True,
        rng_seed: int | None = None,
    ) -> Gen6ObservableBatch: ...


class DiffCMOSSensorAugmentor(nn.Module):
    """P0-PixD (0 deploy params, ~1.1 ms/step): Exact PixelSD.cc 3x3 erf diffusion + same-PixelUID
    linear 2x-MIP superposition + ENC + straight-through threshold.
    PROVENANCE GUARD: reads batch['sim_diffusion_um'] and injects ONLY quadrature excess
    delta_sigma = sqrt(max(0, sigma_target^2 - sim_diffusion_um^2)); strictly no-op when
    sigma_target <= sim_diffusion_um (prevents double-diffusion inflation to 4.24 um on 48a9e3d)."""
    def forward(
        self,
        batch: Gen6ObservableBatch,
        *,
        sigma_target_um: torch.Tensor | None = None,
        enc_electrons: torch.Tensor | None = None,
        dark_rate: torch.Tensor | None = None,
    ) -> Gen6ObservableBatch: ...


class PinpointEDmambaGate(nn.Module):
    """P0-PixC Stage-0 Denoiser (86.4K params, <2.5 ms/evt, 0.24 GFLOPs):
    Intra-plane Morton Spatial-SSM + delta-X0-gated Bidirectional Depth-SSM (Hilbert ray keys)
    + zero-truth Cross-Plane SRD calibration head. Suppresses all 16,489 raw noiseless 48a9e3d
    PixDark hits (0.000360 MeV = 0.1169 MIP; ~8,245 under legacy offline Double-ENC) while
    preserving >99.7% true MIP hits including 0.12-0.24 MIP charge-shared edge pixels."""
    def forward(
        self,
        batch: Gen6ObservableBatch,
        cal_coarse_axis: torch.Tensor,        # (N_act, 5) [v0_xyz_mm, tx, ty] immune to Si dark hits
    ) -> dict[str, torch.Tensor]:
        """Returns: w_phys (N_tot_cl,), clean_cl_mask (N_tot_cl,) bool, srd_plane_logits."""
        ...


class SmartPixStampNet(nn.Module):
    """P0-PixA Stage-1 (0.32M params): Reconstructs 7x7 native pixel stamps (145.6x159.6 um) from R3
    sidecar, FiLM-conditioned on macro shower axis (t_hat_x, t_hat_y). Outputs 3-component
    permutation-invariant MDN sub-pixel positions (3.6-6.0 um), calibrated SPD covariances
    (sigma_min = 2.8/3.0 um), and <20 um 2x-MIP overlap probability.
    HARD PHYSICS CONTRACT: MUST NOT regress single-plane track angle or pT (10 um Si, B=0 T)."""
    def forward(
        self,
        batch: Gen6ObservableBatch,
        macro_axis_txty: torch.Tensor,        # (N_act, 2) float32 [rad]
        w_phys: torch.Tensor,                 # (N_tot_cl,) float32 from PinpointEDmambaGate
    ) -> dict[str, torch.Tensor]:
        """Returns: subhit_xyz_mm (N_sub,3) [fp64/fp32], subhit_cov_xy_mm2 (N_sub,2,2) [fp64],
        subhit_exist_prob (N_sub,), subhit_is_2xmip_prob (N_sub,), subhit_morph_emb (N_sub,32),
        subhit_parent_cl_idx (N_sub,) int64."""
        ...


class PAFlatFormerBackbone(nn.Module):
    """P0-PixA Stage-2 (2.85M params, pure PyTorch): Uncapped O(N*W) 4-block equal-group (W=64)
    alternating-axis FlashAttention (tx-Ray | shifted ty-Ray | intra-plane 2D Morton | polar dilated)
    with continuous log-simplex 4D-nD-RoPE spanning 10 um to 250 mm (zero voxelization, zero spconv)."""
    def forward(
        self,
        subhit_xyz_mm: torch.Tensor,          # (N_sub, 3) float32 [mm]
        subhit_feat: torch.Tensor,            # (N_sub, d_in) float32
        batch_sub_ptr: torch.Tensor,          # (N_act+1,) int64
        v_anchor_mm: torch.Tensor,            # (N_act, 3) float32 [mm]
    ) -> dict[str, torch.Tensor]:
        """Returns: h_global (N_sub, d_si), fixation_cones (N_act, 4, 5) [x0,y0,z0,tx,ty]."""
        ...


class RayShearedFovealDeepCore(nn.Module):
    """P0-PixA Stage-3 (1.15M params): Online GPU scatter rasterizer (0.00 GB extra disk) building
    Top-4 ray-sheared 6-plane x 2-ch x 64 x 64 native 20.8x22.8 um retinas (1.331x1.459 mm) ->
    depth-dilated (1,1,2,2,3) 2.5D ConvNeXt -> sub-pixel bilinear GridSample back-injection."""
    def forward(
        self,
        batch: Gen6ObservableBatch,
        fixation_cones: torch.Tensor,         # (N_act, 4, 5) float32
        subhit_xyz_mm: torch.Tensor,          # (N_sub, 3) float32 [mm]
        h_global: torch.Tensor,               # (N_sub, d_si) bf16/fp32
    ) -> dict[str, torch.Tensor]:
        """Returns: subhit_emb (N_sub, d_si), foveal_tokens (N_act, 4, d_si), foveal_seg_logits."""
        ...


class TripletKinkGNN(nn.Module):
    """P0-PixB Stage-1 (1.95M params): Multi-hypothesis shared-hit 4-state triplet line-graph GNN
    (ETX4VELO paradigm: [straight, weak_kink, brem_W_scatter, fake]) + non-exclusive Sigmoid
    MaskFormer producing 64 shared-hit track slots across ALL 15 planes (0..14)."""
    def forward(
        self,
        subhit_xyz_mm: torch.Tensor,          # (N_sub, 3) float64/float32 [mm]
        subhit_cov_xy_mm2: torch.Tensor,      # (N_sub, 2, 2) float64 [mm^2]
        subhit_emb: torch.Tensor,             # (N_sub, d_si) bf16/fp32
        subhit_parent_cl_idx: torch.Tensor,   # (N_sub,) int64 (allows forked tracks to share root!)
        cal_front_bar_e: torch.Tensor,        # (N_act, 12, 40) float32 [MeV]
    ) -> dict[str, torch.Tensor]:
        """Returns: trk_feat (N_act,64,d_si), trk_state_0 (N_act,64,5), trk_logE_post (N_act,64,2),
        trk_mask (N_act,64), triplet_state_logits (N_tri,4), hit_to_trk_sigmoid (N_sub,64)."""
        ...


class NDIVEBilloirV2(nn.Module):
    """P0-PixB Stage-2 (0.50M params, IEEE-FP64): Floorless 2-step iterative implicit-diff Billoir
    solver (sigma_reg_min = 2.5-3.2 um; ZERO 150 um floor!). Integrates 105-slab exact J_stack MCS
    marginalized over log-energy uncertainty E[E^-2] = exp(-2*mu_E + 2*s_E^2), plus material-density
    X0(z)/lambda_I(z)-aware 1-prong kink LLR Lambda_mat^kink."""
    def forward(
        self,
        trk_state_0: torch.Tensor,            # (N_act, 64, 5) fp64
        trk_logE_post: torch.Tensor,          # (N_act, 64, 2) fp64 [mu_E, s_E] over [0.5, 2500] GeV
        subhit_cov_xy_mm2: torch.Tensor,      # (N_sub, 2, 2) fp64 [mm^2]
        trk_mask: torch.Tensor,               # (N_act, 64) bool
    ) -> dict[str, torch.Tensor]:
        """Returns: vtx_xyz_mm (N_act,9,3) [fp64: 1 PV + 5 SV + 3 Kink], vtx_cov_mm2 (N_act,9,3,3) [fp64],
        vtx_flight_sig (N_act,9), sv_slots_mm (N_act,5,3), trk_ip_um (N_act,64), trk_ip_sig (N_act,64),
        kink_slots_feat (N_act,3,10) [v_kink, d_dca, theta_kink, pT_kink, Lambda_mat_kink]."""
        ...


class IPTSpecCollimator(nn.Module):
    """P0-PixB + P0-PixD (0.20M params): Fits zero-scatter IPT (Planes 12..14, 0.0002 X0) straight
    entry vectors (3-plane OLS sigma_t = 0.091-0.155 mrad; Y bend plane 0.100/0.155 mrad) and
    stitches to smeared (17/580 um) 0.57 T SCT tracks."""
    def forward(
        self,
        trk_state_ipt: torch.Tensor,          # (N_act, <=16, 6) fp64 [x,y,z,tx,ty,sigma_t]
        spec_out: Mapping[str, torch.Tensor],
    ) -> dict[str, torch.Tensor]:
        """Returns: ipt_spec_stitched_feat (N_act, 4, 8), ipt_spec_chi2 (N_act, 8)."""
        ...


class MaskedStereoCalEncoder(nn.Module):
    """All-54-station calorimeter encoder: CleanDAMPEDesat (no f_late, true 3D pmu_xyz)
    + MaskedRMSNorm2D (zero empty-voxel bias) + Stereo-Nexus/Transport-Hydra + 64 3D sub-showers
    + CalMicroTopologyPredictor (24K LUPI student head for ScintOnly)."""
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
          cal_pt_tot_gev (B,2) [GeV], cal_cov_pt_gev2 (B,2,2) [GeV^2],
          cal_distilled_micro_feat (B,5), z_cal_s/u (B, d_cal)."""
        ...


class MCSHGPFUOTAssociation(nn.Module):
    """Stage III (Split-MCS-HGPF-UOT): Energy-adaptive Highland-MCS Student-t cone bias + FP32 5-step
    log-domain Semi-Relaxed Dustbin Sinkhorn over (64 Split-Si + 64 Cal + 8 Spec) -> 64 Particles
    + dustbin e=64 (|sum_{e=0}^{64} I_ve - 1| < 1e-6), plus 2x-MIP early pi0 conversion score."""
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
          part_pid_logits (B,64,6), uot_incidence (B,<=136,65) [fp32 exact row-stochastic],
          cal_neutral_frac (B,64), conv_pi0_score (N_act,64), trk_e_over_p (N_act,64),
          z_joint_shared (B, d_fuse)."""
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

### 3.2 统一优化器与 WSD 调度配置模板（`roadmap/gen6/configs/flagship_gen6_m_fullpix.yaml`）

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

### 4.1 解除 GPU 饥饿与无损 `R3` 全像素加载的四项工程改造（实测目标：从 `245 evt/s` 提至 `~900–1,200 evt/s`）

1. **分片零拷贝 `mmap` 无损 `R3` 双表存储**：将 `Gen6-Train (r=0..9, 2.55M)` 与 `Gen6-Pure-SSL (r=14, 252k)` 按 `r_mod20` 组织为 10+1 个未压缩 `numpy.memmap` 分片目录（全量 `2.55M` `R3` 纯 obs 为 **`16.41–24.57 GB`** [含真值 **`21.96–30.12 GB`**]，活性 `F30+Interm` `R3` 纯 obs 仅 **`2.30–3.44 GB`** [含真值 `3.07–4.22 GB`]；对照 `R1` 纯原像素 `8.32–12.67 GB` obs；消除 `.npz` zlib CPU 解压瓶颈，单进程峰值 RSS 严格 `< 3.5 GB`）；**彻底删除 `max_pix = 2048` / `4096` 截断**，以变长 `varlen` CSR 指针打包全 15 层硅簇与 `n_pix >= 2` 原始像素副表（盘上仅存事例级 `ev_raw_ptr (0.02 GB)`，批内即时 `cumsum` 推导 `cl_raw_ptr`）。
2. **GPU 端向量化 CSR 散射 + 在线 `4×6×64×64` 中央凹光栅化 + `pin_memory=True`**：
   - CPU 预取池（4 线程匹配 HTCondor CPU 配额）仅做连续内存切片、将 `active_si` 事例的无截断 `R3` 簇打包至等组长度（`W = 64` 向上取整对齐，避免 `torch.compile` 重编译风暴），并将紧凑 1D `bar_*` CSR 写入 `pin_memory=True` 缓冲；
   - GPU 端异步 `non_blocking=True` DMA 拷贝后，单次向量化 `scatter_` 构造 `(B, 2, 54, 40)` 量能器网格（PCIe 带宽降 `3.4×`），并由 `index_put_(..., accumulate=True)` 在 `< 0.3 ms/batch` 内在线生成固定形状 `4×6×2×64×64` 中央凹视窗（`0.00 GB` 额外磁盘，100% 适配 CUDA Graphs）。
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

## 5. 自动化测试套件规范（`tests/test_gen6_*.py`，共 6 套；必要但非充分，须配合 §0 `Gate-0` 独立子代理逐行审计）

运行命令：`poetry run python -m unittest discover -s tests -p "test_gen6_*.py"`（全部 6 套在 CPU 或单张 T4 上 `< 120 s` 完成，使用合成微批 `B=4..16`，零触碰封存数据）。

| 测试文件 | 必测用例列表 | 精确通过断言 |
| :--- | :--- | :--- |
| **`test_gen6_unit_and_shapes.py`** | `test_all_branch_toggles_forward_backward`<br/>`test_tier_param_budgets`<br/>`test_zero_batchnorm_and_zero_item_sync` | 遍历 `Gen6Config` 全部 **14 个正交因果分支（16 个配置字段，含 `P0-A/B/C/D`）** 组合验证 `forward/backward` 梯度有限且无死参数；校验质心 `P0 (8.0±0.6M)` 与全像素 `S/M/L (11.0±0.8M / 21.5±1.2M / 35.5±1.8M)` 参数预算；静态钩子审计确认 0 `BatchNorm` 且前向/训练步 `.item()`/`.any()` 同步次数 `== 0`。 |
| **`test_gen6_full_pixel_resolution.py`** *(第 6 套 Priority-#1 专项)* | `test_exact_20p8_22p8_pitch_zero_edge_drift`<br/>`test_zero_cluster_truncation_up_to_35k`<br/>`test_100gev_single_track_ip_below_12um`<br/>`test_pixdark_16489_edmamba_retention_gt_99p5`<br/>`test_diffsensor_no_double_diffusion_on_48a9e3d`<br/>`test_no_single_plane_angle_head_physics_contract` | (1) 核验全像素坐标在 `(col=12787, row=8595)` 边缘像素处与 `Pinpoint_G4` 节距 `0.020800×0.022800 mm` 误差 **`== 0.00 μm`**（杜绝 `+9.6/+11.2 μm` 漂移）；(2) 喂入含 **`35,000`** 簇跨全 `0..14` 层的极端合成事例，断言 `R3` 加载器与 `PAFlatFormer` 截断计数 **`== 0`** 且 `Plane 12..14 (IPT)` 100% 留存；(3) 对合成 `100 GeV` 单径迹经 `NDIVEBilloirV2`（无 `150 μm` 地板）反推 2 平面 IP 误差，断言实测 **`< 12.0 μm`**（`48a9e3d` 扩散下 **`< 7.5 μm`**）；(4) 注入 `48a9e3d` 全部 **`16,489` 个无噪 `0.000360 MeV (0.1169 MIP)` 原始暗击中**（同时覆盖旧版双 ENC `~8,245` 场景），断言单次 ENC 守卫有效且 `PinpointEDmambaGate` 真 `1.0 MIP` $\tau$ 簇保留率 **`> 99.5%`**、暗噪抑制率 `> 99.0%`；(5) 对 `sim_diffusion_um = 3.0`（`48a9e3d`）输入运行 `DiffCMOSSensorAugmentor(sigma_target_um=3.0)`，断言不发生二次 `erf` 卷积膨胀（输出逐位恒等）；(6) 静态检查 `SmartPixStampNet` 输出契约与参数树，断言**零单平面入射角/$p_T$ 回归头**（严守 `10 μm` 零场薄硅物理边界）。 |
| **`test_gen6_truth_leakage.py`** | `test_gate_a_exact_zero_diff`<br/>`test_sct_smearing_and_dedup_active`<br/>`test_no_double_sipm_saturation_on_48a9e3d`<br/>`test_gen6_seal_guard_blocks_all_forbidden` | (1) 随机篡改全部真值键与 `rn_log_u7`，断言推理输出最大绝对差 **`== 0.0`**；(2) 验证开启 `enforce_sct_smearing` 后谱仪误差精确匹配 `0.58 / 0.017 mm`、`0.1 mm` 内重复击中被合并，且 NOMAD 中 `(pmu_x, pmu_y)` 非零；(3) 对 `mc_provenance_id=1` 输入 `14,350 PE`，断言不发生二次饱和压低至 `9,102 PE`；(4) 验证 `Gen6SealAuditGuard` 阻断 `r=12, 13, 15, 16..19` 全部越权路径。 |
| **`test_gen6_masking_leakage.py`** | `test_superjepa_online_recompute_zero_leak`<br/>`test_srd_pixeljepa_masked_plane_zero_leak`<br/>`test_lupi_cal_only_student_zero_si_leak` | (1) 对给定掩码 $M$，大幅篡改被遮蔽区域 $\bar{M}$ 的硅坐标/电荷与闪烁体能量（`×100` 或置乱），断言上下文编码器输出 `f_theta(Pi_M(X))`（含在线重算的 `v_anchor_mm`, `o_route`, `batch_cl_ptr`）逐位差 **`max_abs_diff == 0.0`**；(2) 验证 `SRD-PixelJEPA` 整层遮蔽硅面后篡改被遮蔽平面像素输出差 `== 0.0`；(3) 随机篡改全部硅输入后，断言 `Full-Pixel → ScintOnly LUPI` 纯量能器学生流输出逐位差 **`== 0.0`**。 |
| **`test_gen6_numerical_stability.py`** | `test_ndive_collinear_1tev_fp64_finite`<br/>`test_mcs_uot_log_domain_conservation`<br/>`test_inferno_schur_inequality_and_no_empty_bins`<br/>`test_hydralora_spectral_norm_cap`<br/>`test_cl13_lightcone_fp32_no_cancellation`<br/>`test_pixdark_16489_cluster_preservation` | (1) `< 0.5 mrad` 共线 `2 TeV` 径迹束下 `NDIVEBilloirV2` 前/反向梯度 100% 有限；(2) `Split-MCS-UOT` 在 $d_{\text{MCS}}^2 = 10^6$ 下零下溢且 $\max|\sum_e \mathcal{I}_{ve} - 1| < 10^{-6}$；(3) `Unbinned-INFERNO-v2` 严格满足 **`z0_prof <= z0_stat + 1e-6`** 且无偏梯度与有限差分误差 `< 1e-3`；(4) `SpectralTailHydraLoRA` 真实最大奇异值 $\sigma_{\max}(\Delta W) \le \kappa_l + 10^{-4}$；(5) `3 TeV` 粒子光锥 `Cl(1,3)` $p^2 = m^2$ 相对误差 `< 1e-4`；(6) 注入真实 **`16,489` 个 `0.117 MIP` 暗像素**，真实 `1.0 MIP` 信号簇保留率 **`> 99.5%`**。 |
| **`test_gen6_statistical_contracts.py`** | `test_rn_la_piecewise_fixed_point_invariance`<br/>`test_k5_oof_zero_overlap_assertion`<br/>`test_stage2_zero_main_head_drift`<br/>`test_single_event_iid_invariance` | (1) 合成分布验证从 `w_HT=1.0` 切至 OOF 冷却 + `rn_log_u7_cool` 后最优后验不动点偏差 `< 1e-3`；(2) 验证 $K=5$ 折外索引交集为空；(3) 对 `SpectralTailHydraLoRAWrapper` 优化 20 步后，断言 `logits7, probs4, v_pv_mm, scale_pv_mm` 相对 Stage-1 变化严格为 **`0.0`**；(4) 单事例前向 vs 批内随机混入 15 例其他事件的输出差 **`<= 1e-5`**。 |

---

## 6. 实验日志、可复现性与 Git 治理标准

1. **统一实验 JSON 契约（`/eos/home-x/xcheng/FASER/Pinpoint/results/gen6/<stage>/<run_tag>.json`）**：
   - 必填审计元信息：`git_commit`, `git_dirty`, `config_sha256`, **`fresh_subagent_gate0_signoff_sha256`**, **`gate0_open_blockers == 0`**, `pretrain_seed`, `finetune_seed`, `gpu_name`, `amp_dtype`, `n_params`, `gflops_per_event`（`FlopCounterMode` 实测）, `peak_vram_mb`, `throughput_evt_s`, `wall_time_s`, `seal_violations == 0`, `gate_a_diff == 0.0`, `iid_max_diff`, `stage2_main_head_drift == 0.0`, `oof_overlap_count == 0`；
   - 必填统计评估：`Gen6-Val-Dev` 全 7 组记分卡 + 配对 McNemar（`1%/0.1% FPR`）、配对 DeLong（`W184 Charm AUROC`）与 `chunk_id` 块自助法（`B=2000`）95% CI，以及 `StressGen6-Realistic`（真 `16,489` 暗噪 + `3.0 μm` 扩散 + `17/580 μm` SCT + 非对称 Birks + Rényi 时间）报告。
2. **EOS 空间与产物约束**：仅保留最终模型检查点（`.pt`）、紧凑 `float32` 评估预测（`.npz`）与合并 JSON，不保留中间激活或冗余分片日志；提交脚本精简存于 `~/condor/Pinpoint/gen6/`，提交前按 `AGENTS.md` 检查可用 schedd 负载并记录选择依据。
3. **阶段报告与 Angular Conventional Commits**：每完成一个阶段先在 `workbook/` 写中文 Markdown 报告 `YYYY-MM-DD_stageNNN_gen6_<topic>.md`，再与代码/配置/测试同步提交：
   - `fix(gen6-data): lock 0.020800x0.022800mm pitch, remove max_pix=2048 cap, export lossless R3 dual-table`
   - `feat(gen6-fullpix): add PinpointEDmamba, DiffSensor, SmartPixStampNet, PAFlatFormer and FovealDeepCore`
   - `feat(gen6-vertex): implement TripletKinkGNN, floorless FP64 NDIVEBilloirV2 and IPTSpecCollimator`
   - `feat(gen6-engine): add single-backward EMA-FAMO, Muon-WSD trainer and GPU CSR scatter`
   - `feat(gen6-arch): implement Split-MCS-HGPF-UOT particle association and True-LCAG Topographs`
   - `feat(gen6-tail): add zero-drift SpectralTailHydraLoRA and Unbinned-Profile-INFERNO-v2`
   - `test(gen6): add full-pixel resolution, truth-leakage, masking-invariance, stability and RN-LA suites`
   - `docs(workbook): record stageNNN gen6 pilot validation and IsoFLOP scaling results`
