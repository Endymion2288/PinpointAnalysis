# Pinpoint-Gen6 统一架构蓝图（`PinpointGen6UnifiedNet`）

- **文档定位**：Pinpoint-Gen6 研究蓝图 Deliverable 4（核心模型架构规范）。
- **关联文档**：
  - **第一优先级全像素前端专项蓝图**：[08_full_pixel_resolution_study.md](08_full_pixel_resolution_study.md)（`Engine 0: Pinpoint-FullPix-Frontend` 与训练前独立子代理 `Gate-0 / G1–G7` 宪章）。
  - 上游诊断与研究提案：[01_current_architecture_and_bottleneck_audit.md](01_current_architecture_and_bottleneck_audit.md)、[02_comprehensive_literature_review.md](02_comprehensive_literature_review.md)、[03_candidate_research_proposals.md](03_candidate_research_proposals.md)。
  - 下游实验与工程落地：[05_controlled_experimental_roadmap.md](05_controlled_experimental_roadmap.md)、[06_prioritisation_and_publication_strategy.md](06_prioritisation_and_publication_strategy.md)、[07_implementation_ready_technical_design.md](07_implementation_ready_technical_design.md)。
- **核心设计原则**：
  1. **单一强模型家族模块化演进**：Stage 336/337 实证（`[已实证事实]`）表明，`E5AttnRegTwinNet` 与 `E5ZeroMHAMoENet` 在 Phase-5 `RegimeSimplexBlenderPhase5` 的全部 4 个观测域中权重均为 **`0.0%`**，且单独 4 种子 `E5-0B` 在 `r == 15` 盲测 6/8 项核心指标上击败所谓“13 模型集成”（`Full T@0.1%: 9.35% vs 9.05%`，`F30 T@0.1%: 16.09% vs 15.59%`，`2t Z0_sys: 1.1019σ vs 1.0986σ`）。Gen6 放弃低性价比异构拼盘，聚焦演进单一物理自洽家族 **`PinpointGen6UnifiedNet`**，以 $M \ge 4$ 颗**完全独立端到端（含独立预训练）**随机种子构造严格无偏的 `Gate 4` 认识论协方差。
  2. **第一优先级全像素前端统领 + 去重收敛与正交可证伪**：将 **16 项候选研究提案**（4 项 Priority-#1 全像素提案 `P0-PixA/B/C/D` + 12 项跨探测器/优化/尾部提案）收敛为 **Priority-#1 `Engine 0 (Pinpoint-FullPix-Frontend)` + 三大下游核心引擎（`Engines I–III`）**；全部 14 个正交因果研究分支受 `Gen6Config` 显式开关控制，确保任一模块均可在等算力/等数据下单独证伪。
  3. **严格物理、盲态与训练前审计红线**：推理期 `Gate-A == 0.0`、单事例 `i.i.d. <= 1e-5`；前置强制修复 `Pinpoint_G4` 全链路物理偏差（精确 `0.020800×0.022800 mm` 像素节距消除 `geometry_p0.py:455` `+9.6/+11.2 μm` 漂移、零 `max_pix=2048` 截断与无损 `R3` 双表、`17/580 μm` SCT 涂抹、Provenance 单次 SiPM 饱和与 `sim_diffusion_um` 单次扩散守卫、Rényi 第 3 PE 时间清洗、`Pinpoint-EDmamba` + `>0.24 MIP` 暗噪安全门控、`pix_parent_tid` 真值谱系）；任何训练作业启动前须强制通过**全新独立子代理逐行代码审计 `Gate-0 (G1–G7)`**；严禁触碰已退役 `r == 15` 及永久封存集 `r >= 16`（`Cal-A/Cut-B`）。

---

## 1. 整体模块化架构与提案重叠消解

### 1.1 16 项候选研究提案向 `Engine 0` + 三大核心引擎的收敛映射

为避免架构膨胀与功能重复，将 **4 项 Priority-#1 全像素专项提案**（`P0-PixA/B/C/D`，详见 [08_full_pixel_resolution_study.md](08_full_pixel_resolution_study.md)）与 Deliverable 3 的 **12 项核心提案**收敛至单一统一家族的无重叠模块边界：

| 核心引擎与问题域 | 原始提案来源 | Gen6 统一模块 | 收敛逻辑与净收益 |
| :--- | :--- | :--- | :--- |
| **Engine 0（Priority #1）：原生 `20.8×22.8 μm` 全像素硅前端、去暗噪、亚像素拆簇与去地板微顶点/Kink** | `P0-PixA (FoveaPix-SplitNet)` + `P0-PixB (SubPixel-MicroVertex-KinkGraph)` + `P0-PixC (PixMorph-EDmamba & SRD-PixelJEPA)` + `P0-PixD (DiffSensor-FullPix & Micro-to-Macro UOT-LUPI)` | **`Engine 0: Pinpoint-FullPix-Frontend`**（含 `Stage 0` 去噪/可微传感器 + `Stage I-Si` 无损 `R3` 全像素编码 + `Stage II` 共享击中三元组与去地板 `FP64` 微顶点/Kink） | 彻底根治 `E5-0B` `16×–470×` 空间分辨率劣化与 `20.6%–74.7%` 截断损失：以 `86.4K` `Pinpoint-EDmamba` + 零真值 `Cross-Plane SRD` 与 `sim_diffusion_um` 防二次扩散/防二次 ENC `DiffSensor` 守卫输入；用无损 `R3` 双表 + 零单层测角幻觉的 `7×7` `SmartPixStampNet` MDN 拆簇 + 纯 PyTorch `4D-nD-RoPE` `PA-FlatFormer` + 在线射线剪切 `4×6×64×64` `Foveal-DeepCore` 取代 `2 mm` FISTA/`9.75 mm` Stream B/截断 `ACORN`；用 `ETX4VELO` 共享击中 `Triplet-Kink GNN`（`64` 径迹槽）+ 去 `150 μm` 地板（$\sigma_{\text{reg,min}}=2.5\text{–}3.2\,\mu\text{m}$）能量自适应 `FP64 NDIVE-Billoir-v2`（`9` 顶点/Kink 槽）+ 材料 $X_0(z)/\lambda_I(z)$ Kink 似然 + 无散射 `IPT (0.091–0.155 mrad; Y 弯曲面 0.100/0.155 mrad) ↔ Spec` 准直桥正面释放 `5.7–9.1 μm` 极限 IP 分辨力（原 `C-1` 质心 `PTv3` `48` 槽保留为可消融回退对照）。 |
| **Engine I：粒子级跨模态关联与带电/中性簇射分离** | `P2 (MCS-UOT & PID-CoMM)` + `C-1 (HGPflow)` + `C-2 (TopoDecay-MIParT)` + `P0-PixD (Split-MCS-UOT)` | **`Stage III: Split-MCS-HGPF-UOT`** + **`Stage IV: TopoDecayReasoner`** | 消费 `Engine 0` 拆分多叉子径迹（含 `<20 μm` `2× MIP` 转换对标记与无地板异方差协方差）及全 54 站 3D 量能器子簇，以精确解析 Highland-MCS 散射锥偏置 $\log(1+d_{\text{MCS}}^2)$ 与磁场偏转外推 $d_{\text{mag}}^2$ 驱动 **5 步对数域 `FP32` 半松弛含汇点 Sinkhorn（$\tau_{\text{src}}=\infty$ 覆盖 64 粒子槽 + 1 噪声汇点 $e=64$，$\tau_{\text{tgt}}<\infty$，末步精确行归一 $\sum_{e=0}^{64} \mathcal{I}_{ve} \equiv 1$）**，产出严格能量守恒的 `<=64` 统一物理粒子槽（显式给出中性 $\pi^0/\gamma$ 份额 $\eta_j^{\text{neu}}$、早期转换标记与径迹 $E/p$），随即送入单次 `FP64 64×64` 异面线 DCA 的 `TopoDecayReasoner`；`PID-CoMM` 收敛为跨模态预训练/正交约束目标。 |
| **Engine II：多任务平衡、吞吐加速、无遗忘优化与缩放引擎** | `P4 (Carpe-RN-Scale)` + `D-1 (OrthoPLE-FAMO-WSD)` | **`Gen6TrainEngine`** + **`ObservableFiLM-TaskPLE`** | 用轻量 `Observable-FiLM` × 2 层 3-簇 `Task-PLE`（`Cls` / `Vtx` / `Kin-Topo`）替换浪费 50% FLOPs 且 `e2_interm` 丢 5/6 站的稠密 4-Expert MoE；用**单次反传 $\mathcal{O}(1)$ 保底 `Primary-Floored EMA-FAMO`** 彻底废除 10-pass/双反传 `PerBranchEMAGradCapper`；配合 `Muon(2D) + AdamW(1D/head, LLRD=0.85)` + `WSD`（`2.55M` 零权重流式稳态 $\to$ $K=5$ 折外 OOF 动态 `RN-LA` 冷却）+ `DINOv3 Gram` 锚定。 |
| **Engine III：打破 Stage-2 冻结饱和、可微物理响应与真形状 `INFERNO`** | `P6 (DiffDigit-INFERNO)` + `D-2 (Spectral-Tail-HydraLoRA & Unbinned-Profile-NP)` | **`Gen6TailProfileStage2`** + **`DifferentiablePinpointDigitizer`** | 前端可微响应层（Provenance 守护 `DiffSensor` `erf` 电荷扩散、非对称 $e/h$ Birks、Rényi 3rd-PE 时间、全量 `16,489` 暗噪、`17/580 μm` SCT 涂抹）通过 `torch.func.jvp` 或配对 $\pm 1\sigma$ 差商输出真实形状切向量，直接驱动顶层 **`Spectral-Tail-HydraLoRA`**（`0.0000` 主任务漂移）上的 **HT 双带 `SOPA-pAUC` + 鞅尾护栏 + 无分箱连续轮廓 Fisher `INFERNO-v2`**。 |

### 1.2 端到端对比架构图（E5-0B vs `PinpointGen6UnifiedNet` + Priority-#1 `Engine 0`）

![E5-0B vs PinpointGen6UnifiedNet End-to-End Architecture](figures/fig1_e50b_vs_gen6_architecture.png)

> 完整原生 `20.8 × 22.8 μm` 全像素前端物理细节与子模块信号流详见 [08_full_pixel_resolution_study.md](08_full_pixel_resolution_study.md) 及图 `Fig. 5`：[figures/fig5_full_pixel_resolution_pipeline.png](figures/fig5_full_pixel_resolution_pipeline.png)。

```mermaid
flowchart TD
    RAW["Pure-Observable Input Batch (Gate-A == 0.0)\nLossless R3 Si Pixels (0.020800x0.022800 mm, 0% Trunc, 15 Planes) | GPU CSR Scint (54 St) | Smeared Spec | o_route"]

    subgraph P0_DIG["Layer 0: Gen6-P0 Clean Physics, Pinpoint-EDmamba & Provenance-Guarded Digitizer"]
        DIG["DifferentiablePinpointDigitizer + DiffCMOSSensorAugmentor (sim_diffusion_um Guard)\nProvenance Single-Sat & Single-Diff Guard | Stage-0 Pinpoint-EDmamba (86.4K, Cross-Plane SRD)\n17/580 um SCT Smear + 0.1 mm Dedup | Renyi 3rd-PE Time Cleanse | Asym e/h Birks"]
    end

    subgraph S1_ENC["Stage I: Priority-#1 Engine 0 Full-Pixel Silicon + All-54-Station Cal + Clean Spec"]
        SI_E["Engine 0B: Pinpoint-FoveaPix-SplitNet (active_si Compacted, 4.32M, Pure PyTorch)\nSmartPixStampNet (7x7 MDN Split, 0 Angle Head) -> PA-FlatFormer (O(N*W), 4D-nD-RoPE)\n+ Online Ray-Sheared Foveal-DeepCore (4x6x64x64 @ 20.8x22.8 um)\nOut: subhit_xyz_mm, subhit_cov_xy_mm2 (3.6-6.0 um), subhit_emb, foveal_tokens"]
        CAL_E["Calorimeter Encoder (All 54 Stations)\nClean DAMPEDesat + MaskedRMSNorm Stereo-Nexus / Transport-Hydra\nOut: V_cal (B, <=64, d_cal), E_hat_sub (B, <=64), st_h (B, 54, d_cal)"]
        SPEC_E["Spectrometer Encoder (10 Clean Feats, 0 Dead Zeros)\nTrue 3D (px, py, pz) + q/p + Smeared Cov\nOut: V_spec (B, <=8, d_sp)"]
    end

    subgraph S2_SLOT["Stage II: Engine 0C Floorless Sub-10 um Micro-Vertex, Kink & IPT-Spec (fp32/fp64)"]
        TRIP["Triplet-Kink Line-Graph GNN + Shared-Hit Sigmoid MaskFormer (64 Track Slots, 15 Planes)\n4-State Triplets (Straight | Weak Kink | W-Scatter | Fake) + Optional Brem-Moliere-KalmanNet"]
        NDIVE["Floorless IEEE-FP64 NDIVE-Billoir-v2 (sigma_reg_min=2.5-3.2 um, ZERO 150 um Floor)\nEnergy-Adaptive J_stack MCS + Material X0(z)/lambda_I(z) 1-Prong Kink LLR + IPT-Spec Collimator\nOut: v_hat_k (B,9,3), C_hat_k (B,9,3,3), sv_slots (B,5,3), kink_slots_feat (B,3,10), ipt_spec_stitched_feat (B,4,8)"]
        TRIP --> NDIVE
    end

    subgraph S3_ASSOC["Stage III: Engine I Particle-Level Cross-Modal Association (fp32)"]
        UOT["Split-MCS-HGPF-UOT (Energy-Adaptive Highland Cone + 5-Step Log-Sinkhorn + Dustbin)\nRow-Stochastic Energy Conservation over (64 Split-Si + 64 Cal + 8 Spec) -> 64 Particles\nExplicit Neutral pi0/gamma Fraction eta_neu, 2xMIP Early Conv Tag & Track E/p"]
        SURP["Branch B2 + P0-D: M3-VarJEPA Surprise + Full-Pixel (Si+Cal -> ScintOnly) LUPI\nOut: surprise_vec (B, 8), cal_distilled_micro_feat (B, 5)"]
    end

    subgraph S4_DECAY["Stage IV: Decay Graph, Clean Kinematics & Anti-Drowning Readout"]
        TOPO["TopoDecayReasoner (MIParT / Optional Broken-Cl(1,3)-GATr)\nSingle-Pass FP64 64x64 Skew-DCA -> Ultrametric True-LCAG (pix_parent_tid)\n7-Node Topographs (PV-had, l-prim, tau, D1, D2, gamma, W)"]
        KIN["CleanFastMTT-v2 (Multi-Prong, Zero-Double-Count, Asym Jacobian)\n+ Fixed 3D NOMAD | Optional Beyond-2: 5D TauShell-FMPE"]
        READ["Engine II: Anti-Drowning Orthogonal Readout [z_iso || z_bulk || z_kin || foveal]\n+ Observable-FiLM x 2-Layer 3-Cluster Task-PLE (Cls | Vtx | Kin-Topo)"]
        TOPO --> KIN --> READ
    end

    subgraph S5_HEADS["Stage V: Immutable Main Heads (W0) & Engine III Zero-Drift Tail Bypass"]
        MAIN["Stage-1 Immutable Heads (W0 Frozen in Phase-2)\nlogits7, probs4, s_tau, proc5_logits, charm_logit, v_pv_mm, scale_pv_mm, v_sv_mm"]
        TAIL["Phase-2 Spectral-Tail-HydraLoRA Bypass (r=16, ||dW||_2 <= 0.25)\nTrained via HT SOPA-pAUC + Martingale Guard + Unbinned INFERNO-v2 -> s_np"]
    end

    RAW --> DIG
    DIG --> SI_E
    DIG --> CAL_E
    DIG --> SPEC_E
    SI_E --> TRIP
    SPEC_E -->|"Smeared Spec Tracks for IPT-Spec Collimator"| NDIVE
    NDIVE --> UOT
    CAL_E --> UOT
    SPEC_E --> UOT
    UOT --> SURP
    UOT --> TOPO
    SURP --> READ
    SI_E -->|"foveal_tokens"| READ
    CAL_E -->|"st_h (All 54 Stations)"| READ
    READ --> MAIN
    READ -.->|"Shared Lower 80% + Top-4 Tail-HydraLoRA"| TAIL
```

---

## 2. 物理信息层级流与 E5-0B 模块去留映射

### 2.1 七阶可微物理层级流（终结 `3×256d` 全局盲池化）

![Pinpoint-Gen6 Hierarchical Particle and Decay Graph Flow](figures/fig2_hierarchical_particle_decay_flow.png)

```mermaid
flowchart LR
    L0["Level 0: Lossless Raw Hits\nSi Pixels (20.8000x22.8000 um, 15 Pl)\nScint Bars (10.5 mm, 54 st)\nSmeared Spec (17/580 um)"]
    L1["Level 1: Denoised R3 & Split Sub-Hits\nPinpoint-EDmamba + DiffSensor\nSmartPixStampNet (7x7 MDN, 3.6-6.0 um)\nMaskedRMSNorm Bars | 0.1mm Dedup Spec"]
    L2["Level 2: Uncapped Full-Pix & Sub-Showers\nPA-FlatFormer (4D-nD-RoPE) + Foveal 4x6x64x64\nTriplet-Kink GNN -> 64 Shared-Hit Si Tracks\n64 3D Cal Sub-Showers (All 54 St) | 8 Spec"]
    L3["Level 3: Unified Particle Tokens\nSplit-MCS-HGPF-UOT Energy-Conserving\n64 Particles (e/brem, mu, h+-, pi0/gamma)\n+ 2xMIP Conv Tag + IPT-Spec Collimator"]
    L4["Level 4: Floorless Sub-10 um Vertices & Kinks\nFP64 NDIVE-Billoir-v2 (9 Slots, sigma_reg=2.5-3.2 um)\n1 PV + 5 Multi-Prong SV + 3 1p-Kink (X0/W-int LLR)"]
    L5["Level 5: True-LCAG Decay Graph\nUltrametric 7-Class Tree\n7-Node Topographs (tau vs D1/D2 vs l-prim)\nCleanFastMTT-v2 + 3D NOMAD"]
    L6["Level 6: Event & Tail Inference\nAnti-Drowning [z_iso || z_bulk || z_kin || fov]\nTask-PLE Main Heads (0.0000 Drift)\nTail-HydraLoRA + Unbinned INFERNO-v2"]

    L0 -->|"EDmamba + DiffSensor\nR3 + 7x7 MDN Split"| L1
    L1 -->|"PA-FlatFormer + Foveal-DeepCore\nTriplet-Kink GNN | Stereo-Nexus"| L2
    L2 -->|"Energy-Adaptive MCS Cone\n5-Step Log-Sinkhorn + IPT-Spec"| L3
    L2 -->|"Implicit Diff 3x3 Cholesky\nExact-Stack J_stack MCS (0 Floor)"| L4
    L3 -->|"Single FP64 64x64 DCA\nMIParT / Plucker-GATr"| L5
    L4 -->|"Sub-10um IP_sig & Kink LLR"| L5
    L5 -->|"Isolation Gate + FiLM-PLE"| L6
```

该层级直击 [01_current_architecture_and_bottleneck_audit.md](01_current_architecture_and_bottleneck_audit.md) 与 [08_full_pixel_resolution_study.md](08_full_pixel_resolution_study.md) 查明的五级物理信息损失：
1. **前端无损像素保留与暗噪/扩散免疫（Level 0 → Level 1）**：锁死 `0.020800 × 0.022800 mm` 精确节距（根除 `geometry_p0.py:455` `+9.6/+11.2 μm` 漂移），彻底废除 `N_MAX_CLUSTERS=4096` 与 `Phase2/3CSRLoader` `max_pix=2048` 静默截断（`0.00%` 截断）；在 `48a9e3d` `PixDark = 1e-5`（`PixelSD.cc:191-224` 原样落盘全部 **`16,489`** 个精确 `0.000360 MeV = 0.1169 MIP` 无噪单像素暗点；仅旧版 `fast_rdf_extractor.hpp:1160` 离线二次 ENC 才将其误切至 `~8,245`）下，先以 Provenance 单次 ENC 守卫杜绝双倍 ENC，再由 `86.4K` `Pinpoint-EDmamba`（层内 `Spatial-SSM` + $\Delta X_0$ 调制跨层 `Depth-SSM` + 零真值 `Cross-Plane SRD`）保留 **`>99.7%`** 真 MIP 含分裂边缘像素，并经 `sim_diffusion_um` 守卫的 `DiffSensor` 防止跨版本域崩塌；同时强制执行 `17/580 μm` SCT 涂抹、`0.1 mm` 去重与 Provenance 单次 SiPM 饱和守卫。
2. **原生 `20.8 μm` 2D 拆簇与消除 `2 mm / 9.75 mm` 空间糊化（Level 1 → Level 2）**：以无单层测角幻觉的 `SmartPixStampNet`（`7×7` 像素戳置换不变 3 模 MDN）拆分 `15–55 μm` 合并 2/3-prong 簇并标记 `<20 μm` `2× MIP` 重叠；以纯 PyTorch 无截断 `O(N·W)` `PA-FlatFormer`（`4D-nD-RoPE` 横跨 `10 μm–250 mm`）+ 在线 GPU 射线剪切 `4×6×64×64` `Foveal-DeepCore` + `ETX4VELO` 共享击中 `Triplet-Kink GNN`（64 非互斥 `Sigmoid` 槽）彻底淘汰 `2 mm` FISTA、`384` 点 `ACORN`、`64/面 + p=8 GeV (388 μm)` `extract_tracklets_gpu` 及 `9.748 mm` 混池 `Stream B`；量能器端用 `MaskedRMSNorm2D` 根除空体素偏置并输出全 `54` 站 `<=64` 3D 子簇。
3. **去 `150 μm` 地板微米外推与跨探测器微-宏桥接（Level 2 → Level 3 & Level 4）**：废除 `DifferentiablePVSVFitter` 的 `+0.0225 mm² (150 μm)` 硬地板，用耦合 `[0.5, 2500] GeV` 能量不确定度的精确层叠积分 $J_{\text{stack}}$ 与仅 `2.5–3.2 μm` 传感器底噪驱动 `FP64 NDIVE-Billoir-v2`（规范 **`9` 槽**：`1 PV + 5 SV + 3 1p-Kink`，`W-int` 由逐槽材料密度头标记），将 `100+ GeV` 理论 IP 分辨力从 `150.3 μm` 恢复至 **`5.7–9.1 μm`**（精确 `W_Front` 中点杠杆 `12.505 mm`，`100 GeV` 为 `9.1 / 6.0 μm`，释放 `86.7%` 亚 `150 μm` 1-prong $\tau$ 与材料密度 $X_0(z)/\lambda_I(z)$ 感知 1-prong Kink）；经 `Split-MCS-HGPF-UOT` 分离带电径迹 $E/p$、早期 `2× MIP` 转换与伴生中性 $\pi^0/\gamma$，并以复活的无散射 `IPT (12..14)`（三平面 OLS 角分辨 **`0.091–0.155 mrad`**，其中磁场 $B_x=0.57\text{ T}$ 偏转 Y 面为 `0.100 / 0.155 mrad`）准直桥锚定涂抹后 `0.57 T` 磁谱仪。
4. **恢复真实衰变谱系、全像素 `LUPI` 蒸馏与抗簇射淹没（Level 3/4 → Level 5 → Level 6）**：补齐 `pix_parent_tid` 后，单次 `FP64 64×64` 异面线 DCA 驱动超度量 `True-LCAG` + 7 节点 `Topographs`；`CleanFastMTT-v2` 消除 $p_T$ 双重计数；全像素 `Front30/Interm150 → ScintOnly` 特权 `LUPI` 将细粒度微拓扑惠及 `75.7%` 无硅事例；最终经正交隔离读出 $[\mathbf{z}_{\text{iso}} \,\|\, \mathbf{z}_{\text{bulk}} \,\|\, \mathbf{z}_{\text{kin}} \,\|\, \mathbf{z}_{\text{fov}}]$ 阻断 DIS 簇射淹没。

### 2.2 E5-0B 全模块 Keep / Fix / Redesign / Remove 处置总表

| `src/analysis/flavour/gen5/` 模块与精确位置 | E5-0B 实测参数 | 处置裁决 | Gen6 精确演进路径 |
| :--- | ---: | :---: | :--- |
| `geometry_p0.py:47-103, 455-456` | — | **Keep + Fix** | 保留 P0 Z 校正；**修复 `L455-456` 硬锁 `PITCH_X_MM=0.020800, PITCH_Y_MM=0.022800`**（消除 `+9.6/+11.2 μm` 边缘漂移）；强制激活 `TRACKER_SIGMA_X_MM=0.58, TRACKER_SIGMA_Y_MM=0.017`；新增 72 探测面与 105 薄片精确物质预算表 `J_stack`。 |
| `fast_rdf_extractor.hpp:327-465, 1027, 1142-1236` & `build_csr_cache_rdf.py:445-554` & `rn_la_and_stage2.py:1144` | — | **Fix → Redesign** | **升级无损 `R3` 双表提取与变长加载**：彻底废除 `N_MAX_CLUSTERS=4096` 与加载器静默 `max_pix=2048`（`0.00%` 截断，完整保留全部 `0..14` 硅层）；导出 `14 B/cl` 全形态主表 + `n_pix>=2` 原始像素副表 + `sim_diffusion_um` / `mc_provenance_id`（杜绝二次饱和与二次扩散）+ `pix_parent_tid` / `sig44_label` + `0.1 mm` 谱仪去重。 |
| `calorimeter_desat.py:691,1100-1450` (`DAMPEDesat` + `NOMAD`) | `828,534` | **Keep + Fix** | 保留 Tobit 去饱和核；**剥离 `dt_rel > 2.5 ns` `f_late` 伪影通道**；修复 `L1293` 读 `"spec_feat"` 恢复非零 3D `(pmu_x, pmu_y, pmu_z)`。 |
| `phase2/ec2_spconv_lca.py:136-410` (`SpConvNuGraph2CalEncoder`) | `1,375,604` | **Redesign** | 替换 mask 前 `GroupNorm(8,C)` 为零空体素偏置 `MaskedRMSNorm2D`；输出全 `54` 站 `st_h` + `<=64` 局部 3D 子簇；Branch Beyond-3 可切换 $X_0/\lambda_I$ `Transport-Hydra`。 |
| `silicon_tracker.py:304-1009` & `ec2_spconv_lca.py:462-598` & `unified_spconv_moe_pvsi.py:967-1308` (`FISTA`, `ACORN`, `extract_tracklets_gpu`, `Stream B`) | `510,253` | **Remove & Replace (`Engine 0`)** | **彻底移除 `2 mm` FISTA 粗网格、`384` 点 ACORN、`64/面 + p=8 GeV (388 μm)` 39 层 Python 循环及 `9.748 mm` 1D 混池 Stream B**；以 Priority-#1 **`Engine 0`（`Pinpoint-EDmamba` + `DiffSensor` + `SmartPixStampNet` + `PA-FlatFormer 4D-nD-RoPE` + `Ray-Sheared Foveal-DeepCore 4×6×64×64` + `Triplet-Kink GNN`）** 全面替代（原 `C-1` 质心 `PTv3` 留作等算力消融对照）。 |
| `silicon_tracker.py:1016-1239` (`HighlandKalmanFactorGraph`) | `141,832` | **Upgrade** | 解除 `[1, 120] GeV` 动量封顶，升级为 `[0.5, 2500] GeV` 能量自适应精确层叠积分 `J_stack` 协方差引擎；Branch Beyond-1 可叠加 4 模态非高斯跳跃-扩散 **`Brem-Molière-KalmanNet`**。 |
| `silicon_tracker.py:1240-1394` (`DifferentiablePVSVFitter` + `Plane-Z`) | `80,993` | **Fix + Upgrade** | **删除 `L1265-1266` 的 `+0.0225 mm² (150 μm)` 硬方差地板**，保留 `FP64` 几何核并升级为 **Floorless `FP64 NDIVE-Billoir-v2`**（$\sigma_{\text{reg,min}}=2.5\text{–}3.2\,\mu\text{m}$ + 3×3 Cholesky 隐式微分 + 材料密度 $X_0(z)/\lambda_I(z)$ 感知 1-Prong Kink 槽 + `IPT-Spec` 准直桥）。 |
| `unified_spconv_moe_pvsi.py:154-495` (`RecoilWeakDecayLCAGV3` + `FastMTT_4d`) | `478,092` | **Redesign** | 修复 `pix_parent_tid` 后扩至 `64` 多模态粒子槽的**超度量 `True-LCAG` + 7 节点 `Topographs`**；用零双计数多体非对称 Jacobian **`CleanFastMTT-v2`**（Beyond-2 可叠加 5D `TauShell-FMPE`）替代破损 `FastMTT_4d`。 |
| `ec2_spconv_lca.py:603-715` (`GatedResidualMultimodalFusion`) | `1,068,112` | **Remove & Replace** | **彻底移除** `3×256d` 全局盲池化融合；替换为 **`Split-MCS-HGPF-UOT`** 粒子级跨模态散射锥关联（含拆簇多叉与 `2× MIP` 转换对）+ **`Full-Pixel → ScintOnly LUPI`**。 |
| `unified_spconv_moe_pvsi.py:2115-2285` (`Observable Top-2 MoE`) | `1,576,872` | **Fix → Redesign** | `Gen6-P0` 修复 `e2_interm` `[:18]` 截断；核心 Gen6 升级为 **`Observable-FiLM` × 2 层 3-簇 `Task-PLE`**，正交隔离区域适应与任务梯度。 |
| `unified_spconv_moe_pvsi.py:1586-1632` (`sally_head`) | `68,115` | **Remove** | **彻底删除**（回归启发式/观测量冗余代理且 Phase-5 NSBI 零引用）；清理 `spec_feat` 14 死零列与 `global_feat` 9 死零列。 |
| `phase4/phase0b_relational_pretrain.py` (`Phase-0B`) | `289,133` | **Redesign** | 升级为 **Phase-0C `SRD-PixelJEPA + Pinpoint-SuperJEPA + PID-CoMM`**：100% 预训练全像素微顶点前端（$\sigma_{\min}=2.0\,\mu\text{m}$ Laplace + `7×7` 形态填补 + 零真值 `Cross-Plane SRD` + `6D` 拐折惊喜度）并原生混批 `Pure-SSL (r==14, 252k)`、分域 `SIGReg`、Tobit 能量填补与 `DINOv3 Gram` 锚定。 |
| `losses_and_health.py` (`PerBranchEMAGradCapper`) & `rn_la_and_stage2.py:1433-1486` | — | **Remove & Replace** | **彻底删除** 10-pass 与 7/8 步双次 `.backward()`；替换为单次反传 $\mathcal{O}(1)$ **`Primary-Floored Stratified EMA-FAMO`**。 |
| `rn_la_and_stage2.py:134-262` (`RN-LA`) & `nsbi_phase5_closure.py` (`NSBI/CARL`) | — | **Keep + Harden** | 严格保留 Theorem 3.1 `RN-LA` 与 `WhitenedQuadraticNSBIEngine`；补全分段动态偏移、$K=5$ OOF 挖掘、生成支撑度阻尼与逐箱 $N_{\text{eff,bin}} \ge 25$ 护栏闭合未修正 `raw Gate 1/2 < 1.30`。 |
| `rn_la_and_stage2.py:636-931` (`StratumRoutedNPHeadV3`) & `tail_dro_inferno.py` (`INFERNO`) | `149,990` | **Redesign** | 替换 100% 冻结（`+0.00 pp`）与半失效 12-bin `INFERNO` 为主任务零漂移 **`Spectral-Tail-HydraLoRA` + HT `SOPA-pAUC` + 鞅尾护栏 + 无分箱连续轮廓 `INFERNO-v2`**。 |
| `phase5/models_phase5.py` (`E5AttnRegTwinNet`, `E5ZeroMHAMoENet`) | `~16.1M` | **Remove** | **废弃 `0.0%` 权重异构拼盘**，算力集中服务于 `PinpointGen6UnifiedNet` 单一家族的 $M \ge 4$ 独立端到端种子。 |

---

## 3. 精确张量规格、数值精度分层与三档嵌套缩放预算

### 3.1 模块连接张量维度、精度与物理单位总表

| 阶段 / 张量名 | 精确 Shape | 强制精度 Dtype | 物理单位与数值域 | 稳定性与反泄漏约束 |
| :--- | :--- | :---: | :--- | :--- |
| **`R3` 主表**: `cl_plane`, `cl_peak_col/row`, `cl_morph_feat`, `batch_cl_ptr` | `(N_cl,)`, `(N_cl, 8)`, `(N_act+1,)` | `u8 / u16 / fp32 / i64` | 零截断全部 15 层（单事例可达 `35,000+` 簇）；`0.020800×0.022800 mm` 精确节距 | 严禁 `max_pix=2048/4096` 截断；`sim_diffusion_um` 防二次扩散 |
| **`R3` 原始副表**: `raw_subpix_rcq`, `ev_raw_ptr`（盘上） / `cl_raw_ptr`（批内实时推导） | `(N_mpix, 3)`, `(N_act+1,)` | `i8, i8, fp16 / i64` | 仅存 `n_pix>=2` 簇的 `(Δcol, Δrow, q_mip)`；盘上仅存事例级 `ev_raw_ptr`（`0.02 GB`），批内由 `cumsum(where(n_pix>=2, n_pix, 0))` 即时导出 `cl_raw_ptr`（省 `8.89 GB` 磁盘！） | 驱动 `7×7` `SmartPixStampNet` 与 GPU 在线 `4×6×64×64` 中央凹光栅化 |
| `scint_pe_grid`, `scint_time_grid` | `(B, 2, 54, 40)` | `float32`（GPU 端散射） | `PE` $\in [0, 14400]$ / Rényi 清洗时间 `ns` | `mc_provenance_id` 禁二次饱和；剥离 `f_late` 伪影 |
| `spec_hits_smeared`, `spec_feat_clean` | `(B, 32, 6)`, `(B, 10)` | `float32` | `mm, rad, GeV^-1`（`0.58/0.017 mm` 涂抹 + `0.1 mm` 去重） | 0 死零列；恢复真实 3D `(pmu_x, pmu_y, pmu_z)` |
| **`Engine 0B`**: `subhit_xyz_mm`, `subhit_cov_xy_mm2`, `subhit_emb`, `foveal_tokens`, `w_phys` | `(N_sub, 3)`, `(N_sub, 2, 2)`, `(N_sub, d_si)`, `(N_act, 4, d_si)`, `(N_sub,)` | **`fp64/fp32`** / **`fp64`** / `bf16` / `bf16` / `fp32` | 拆分亚像素坐标 `mm` / 异方差协方差 `mm^2`（`3.6–6.0 μm`）/ 4 视窗特征 / `EDmamba` 存活门 | `active_si` 活性压缩（`ScintOnly` 0 FLOPs）；禁 `bf16` 坐标；0 单层测角头 |
| `V_cal`, `E_hat_sub`, `st_h` | `(B, 64, d_cal)`, `(B, 64)`, `(B, 54, d_cal)` | `bf16` / `fp32` / `bf16` | 3D 子簇特征 / 退饱和能量 `MeV` / 全 54 站状态 | `MaskedRMSNorm2D` 仅统计有效单元，空体素恒 `0` |
| **`Engine 0C` 径迹/顶点**: `T_si`, `trk_state_0`, `trk_cov_0`, `v_hat_k`, `C_hat_k`, `S_L` | `(N_act, 64, d_si)`, `(N_act, 64, 5)`, `(N_act, 64, 4, 4)`, `(B, 9, 3)`, `(B, 9, 3, 3)`, `(B, 9)` | `bf16` / `fp32` / **`fp64`** / **`fp64`** / **`fp64`** / `fp32` | 64 非互斥共享击中径迹槽（质心回退 `48`）/ **9 顶点槽**（`1 PV + 5 SV + 3 1p-Kink`，`W-int` 由逐槽材料密度头标记）`mm, mm^2` | 彻底废除 `150 μm` 硬地板（仅留 `2.5–3.2 μm` 底噪 + 能量自适应 $J_{\text{stack}}$） |
| **`Engine 0C` Kink/IPT**: `kink_slots_feat`, `ipt_spec_stitched_feat`, `cl_kink_surprise` | `(B, 3, 10)`, `(B, 4, 8)`, `(N_cl, 6)` | `float32` | 1-Prong Kink ($\hat{\mathbf{v}}_{\text{kink}}, \theta, \Lambda_{\text{mat}}^{\text{kink}}$) / `IPT 0.091–0.155 mrad`（Y 弯曲面 `0.100/0.155 mrad`）`↔ Spec` / 6D 拐折惊喜度 | 交点求解锁 `FP64`；`IPT` 零散射矢量校准 `17/580 μm` 涂抹后 TeV 缪子 |
| `uot_incidence` ($\mathcal{I}_{ve}$), `eta_neu`, `conv_pi0_score` | `(B, <=136, 65)`, `(B, 64)`, `(N_act, 64)` | **`float32`** | 半松弛含汇点行随机传输阵 ($\sum_{e=0}^{64} \mathcal{I}_{ve} \equiv 1$) / 中性份额 / 早期 `2× MIP` 转换分 | `@autocast(enabled=False)` 对数域 5 步半松弛 Sinkhorn + Student-$t$ 散射核 |
| `Z_part`, `part_p4_gev`, `part_pid` | `(B, 64, d_fuse)`, `(B, 64, 4)`, `(B, 64, 6)` | `bf16` / `fp32` / `fp32` | 64 统一粒子槽（含中性 $\pi^0/\gamma$ 与 $\mu$）/ `GeV` | 单次 `64×64` FP64 异面线 DCA（省 78% FP64 算力） |
| `true_lcag_logits`, `topograph_probs` | `(B, 64, 64, 7)`, `(B, 64, 7)` | `float32` | 7 类超度量真谱系 / 7 竞争潜母节点归属 | 训练期用真 `pix_parent_tid`；推理期零真值 |
| `fastmtt_v2_feat`, `surprise_vec`, `cal_distilled_micro_feat` | `(B, 8)`, `(B, 8)`, `(B, 5)` | `float32` | 多体去重 $m_{\text{vis}}, m_T, \ell_{\text{Jac}}, \cos\phi$ / 8D 意外度 / 5D 全像素 `LUPI` 微拓扑 | `LUPI` 学生流物理剥离全部硅输入（零泄漏） |
| `logits7`, `probs4`, `s_tau`, `s_np` | `(B, 7)`, `(B, 4)`, `(B,)`, `(B,)` | **`float32`** | 对数几率 / 概率 / Stage-1 & Stage-2 尾部统计量 | `rn_log_u7` 推理期严格剥离（`Gate-A == 0.0`） |

### 3.2 三档嵌套 IsoFLOP 缩放规格预算（质心对照 vs 全像素 `Engine 0` 旗舰）

扩容参数**定向倾斜给高空间瓶颈**（Priority-#1 全像素硅前端 `Engine 0`、跨模态粒子流关联、衰变图、量能器纵深），对近饱和模块（`NDIVE` 几何核、`Spectrometer`、`DAMPEDesat`）保持紧凑宽度。在 `Gen6-M` 旗舰档位中，完整 `Engine 0` 占 **`~7.25M`** 参数（`EDmamba 0.086M` + `SmartPixStampNet 0.32M` + `PA-FlatFormer 2.85M` + `Foveal-DeepCore 1.15M` + `Triplet-Kink GNN 1.95M` + `Floorless NDIVE-v2 0.50M` + `IPT-Spec/Split-UOT/CalMicro 0.39M`，替代原 `~3.5M` 质心硅分支，净增约 `+3.0–3.5M`）：

| 规格档位 | 隐维 `(d_si, d_cal, d_fuse)` | 深度 `(Engine0/Cal, Assoc, Topo, PLE)` | 骨干参数量（质心基线 / **含 `Engine 0` 全像素** + LoRA） | 单事例 GFLOPs（全批均摊估算；实测前标 `未测量`） | H100 MIG (`B=128–256, bf16+compile`) 峰值 VRAM / 吞吐估算 | `2.55M×5 + 800k×4` 单种子墙钟估算 |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **`Gen6-P0 / S`**（等参对照） | `(128, 128, 256)` | `(2, 2, 2, 2)` | `~8.0M` / **`~11.0M`** (`+0.32M`) | 未测量（估 `0.65 / 1.10`） | `~8.0–11.5 GB` / `~1,000 evt/s` | `~4.0–4.5 GPU-h` |
| **`Gen6-M`**（全像素主力旗舰） | `(192, 192, 384)` | `(4, 3, 3, 2)` | `~18.5M` / **`~21.5M`** (`+0.42M`) | 未测量（估 `1.55 / 2.25`，其中硅主干 `~5.8` 仅算活性例） | 硅 `< 2.0 GB`，整模 `~8.5–18.5 GB` / `~720–900 evt/s` | `~6.2 GPU-h` |
| **`Gen6-L`**（缩放上限） | `(256, 256, 512)` | `(6, 4, 4, 2)` | `~32.0M` / **`~35.5M`** (`+0.58M`) | 未测量（估 `2.85 / 3.60`） | `~27.5 GB` / `~460 evt/s` | `~9.6 GPU-h` |

> **实测口径要求（门禁 `G7`）**：进入 Stage G6-0 与全像素 Pilot 前，必须由 `eval_and_profile.py` 调用 `torch.utils.flop_counter.FlopCounterMode` 与 `torch.cuda.max_memory_allocated()` 实测并覆写上述估算项。

---

## 4. 三阶段训练流水线、梯度/Lipschitz 边界与零真值推理流

![Pinpoint-Gen6 Three-Phase Training and Zero-Drift Tail Adaptation](figures/fig3_three_phase_training_and_tail_adaptation.png)

```mermaid
flowchart TD
    subgraph PH0["Phase-0C: Teacher-Free Hybrid Full-Pixel Pretraining (Gen6-Train + Pure-SSL r==14)"]
        P0_DATA["Mixed Batch (B=256): 192 Labeled MC (r=0..9) + 64 Unlabeled Pure-SSL (r=14)\nOnline DiffCMOSSensorAugmentor (sim_diffusion_um Guard) + Lossless R3 Raw Pixels"]
        P0_OBJ["100% Engine 0 SRD-PixelJEPA/MAE (Zero-Leak Recompute, sigma_min=2.0 um Laplace, 7x7 Morph, Cross-Plane SRD)\n+ Macro SuperJEPA + Regime-SIGReg + Tobit Infilling + PID-CoMM + Sophon-44 + Full-Pixel LUPI"]
        P0_OUT["Save Independent Pretrained Trunk theta_pre (M >= 4 Independent Seeds)\nDiscard Pretrain Heads (Keep 6D Kink Surprise); Freeze theta_pre as DINOv3 Gram Teacher"]
        P0_DATA --> P0_OBJ --> P0_OUT
    end

    subgraph PH1["Phase-1: Full-2.55M WSD Streaming + K=5 OOF Cooldown RN-LA"]
        P1_STAB["Stage 1A (Warmup 5% + Stable 75%): Full 2.55M Streaming (w_HT == 1.0, rn_log_u7 == 0)\nSingle-Backward O(1) Primary-Floored EMA-FAMO + Muon(2D)/AdamW(LLRD=0.85)\n+ DINOv3 Physics-Gram Anchoring + DiffSensor CMOS-Invariance Co-Training"]
        P1_COOL["Stage 1B (Cooldown 20%): K=5 Chunk-Modulo OOF Pool (800k, 100% F30/tau, 0% Overlap)\nPiecewise-Exact Dynamic RN-LA Offset + Optional Late 15% Physics-SAM"]
        P1_OUT["Freeze Stage-1 Weights W0 (Lock BA4, NLL, ECE, Non-Tau Eff, 9/9 PV Pulls)\nOptional Same-Family Independent-Seed Greedy Soup"]
        P1_STAB --> P1_COOL --> P1_OUT
    end

    subgraph PH2["Phase-2: Zero-Drift Tail & Systematic-Profile Adaptation"]
        P2_FREEZE["One-Time Pre-Phase-2 Cache via Frozen Lower 80% (no_grad): H^(L0)(x^0) & H^(L0)(x^(+-k))\nMain Head Path (W0): STRICT STOP-GRAD (0.0000 Main-Task Drift Guaranteed!)"]
        P2_LORA["Top-4 Blocks: Spectral-Tail-HydraLoRA (r=16, ||dW||_2 <= 0.25, Zero-Init B_m)\nObjective: HT Dual-Band SOPA-pAUC [0.1%, 1%] + Martingale-Tail Guard\n+ Profile Fisher INFERNO-v2 (Pre-Cached DiffDigit Tangents + Soft-Quantile Kernel)"]
        P2_NSBI["Gen6-Screen (r==10) Locked Closure: Support-Damped Bag5ResMLP CARL (N_eff,bin >= 25)\n+ Asymmetric Quadratic Morphing + Whitened NSBI (Raw Gate 1 & 2 < 1.30)"]
        P2_FREEZE --> P2_LORA --> P2_NSBI
    end

    PH0 --> PH1 --> PH2
```

### 4.1 Phase-0C：无教师混合全像素预训练（`SRD-PixelJEPA` + `SuperJEPA`, `Gen6-Train + Pure-SSL r==14`）
- **数据混批与在线传感器域覆盖**：每批 `B = 256` 由 `192` 例 `Gen6-Train (r in 0..9)` + `64` 例零真值 `Gen6-Pure-SSL (r == 14)` 构成（含硅事例分层过采样 `3×–4×`，分域 `SIGReg` 免疫先验偏移）；同步激活 `sim_diffusion_um` 守卫的 `DiffCMOSSensorAugmentor`（覆盖 `dbbdb51` 至 `48a9e3d` `3.0 μm` 扩散、`ENC ≤ 55 e-` 与 `PixDark ≤ 3×10^{-5}`），从源头根除“`n_pix>=2` 即多迹”伪捷径。
- **100% 覆盖 `Engine 0` 微顶点前端 + 零掩码泄漏硬契约**：彻底终结 Stage 328 微顶点分支 `0%` 预训练与 `675 μm` 模糊墙——对激活硅层（$|\mathcal{L}_{\text{act}}| \ge 4$ 时保留首尾边界层、随机整层遮蔽 1–2 个内部平面）与量能器站块执行掩码前，**物理剔除被遮蔽击中并在可见子集 $\Pi_M(\mathcal{X})$ 上在线从头重算 `v_anchor_mm`、`o_route` 与 `cu_seqlens`**（门禁 `G4` 验证逐位差 `== 0.0`），对被遮蔽层执行三项原生微米重建：
  1. **原生亚像素重尾 Laplace 轨迹插值（精度下限 $\sigma_{\min} = 2.0\,\mu\text{m}$，较 Stage 328 提升 `337×`）**；
  2. **`7×7` 电荷形态与 `2× MIP` 重叠填补**（预测 $\ln q_c$, $e_{\max}/e_{\text{sum}}$ 与多峰/双迹指示，严守 `10 μm` 薄硅边界不回归单层角度）+ 零真值 **`Cross-Plane SRD`** 盲层去暗噪自监督；
  3. **推理期保留 6D 跨层微米拐折惊喜度特征**（外推马氏残差显著度 + 下游电荷跃升比），以及 **`Full-Pixel → ScintOnly LUPI`** 细粒度微拓扑蒸馏（纯观测教师输出，在 `r == 14` 同样生效）。
- **目标函数**（全主干含 `Engine 0` 100% 可训练、零 EMA 教师、单次反传）：
  $$\mathcal{L}_{\text{Phase-0C}} = \frac{1}{B}\sum_{i=1}^B \Big[ m_i^{\text{lab}} \big(\mathcal{L}_{\text{phys-rel}}^{(i)} + 0.40\,\mathcal{L}_{\text{Sophon-44}}^{(i)} + 0.25\,\mathcal{L}_{\text{UOT-PF}}^{(i)}\big) + \omega_i^{\text{tail}}\big(\mathcal{L}_{\text{SRD-PixJEPA}}^{(i)} + \mathcal{L}_{\text{JEPA}}^{(i)} + 0.25\,\mathcal{L}_{\text{Tobit}}^{(i)}\big) + 0.50\,\mathcal{L}_{\text{PID-CoMM}}^{(i)} + 0.20\,\mathbb{I}_{\text{has\_si}}^{(i)}\mathcal{L}_{\text{Pix-LUPI}}^{(i)} \Big] + 0.08\,\mathcal{L}_{\text{SIGReg}}^{\text{regime}}$$
- **种子独立性硬契约**：$M \ge 4$ 颗进入下游评估与 `Gate 4` 的种子，必须各自从独立随机初始化跑完 Phase-0C，严禁复用单一预训练检查点。预训练完成后丢弃全部预训练解码头（仅保留零真值 6D 拐折惊喜度算子），冻结 `theta_pre` 作为 Phase-1 的 `DINOv3` Gram Teacher。

### 4.2 Phase-1：全量 `2.55M` WSD 流式 + $K=5$ OOF 动态 `RN-LA` 冷却
- **Stage 1A（Warmup 5% + Stable 75%）**：零采样偏置全量流式遍历 `Gen6-Train (2,547,939 例)` `5 epochs`（`w_HT == 1.0`, `rn_log_u7 == 0`, Kish $N_{\text{eff}} = 2.55\text{M}$，较 `Train800k` 提升 **`9.5×`**）。稳态检查点落盘供多路实验复用。
- **Stage 1B（Cooldown 20%）**：学习率退火至 `0.02 * lr`，切入严格 **$K=5$ `chunk_id` 模折块外（Out-of-Fold）** 挖掘的 `800k` 边界强化池（`100% Front30/Interm150 + 100% nutau + OOF Top-15%` 难背景，`0.0%` 样本内重叠），在线切换精确分段偏移 $\mathbf{z}_7^{\text{train}} = f_{\theta,7}(x) + \boldsymbol{\delta}^{(\text{cool})}_{b(x)}$，保证全过程贝叶斯后验不动点严格一致；末 `15%` 冷却步可选开启轻度物理扰动 `SAM`。
- **单次反传总目标**：
  $$\mathcal{L}_{\text{Phase-1}}(\theta) = \sum_{k=0}^{3}\frac{w_k(\boldsymbol{\xi}_t)}{\bar{L}_{k,t}^{\text{detach}}} L_k(\theta) + \lambda_{\text{gram}}(t)\,\mathcal{L}_{\text{Gram}}(\tilde{\mathbf{F}}_\theta, \tilde{\mathbf{F}}_{\theta_{\text{pre}}})$$
  其中 $L_0 = \mathcal{L}_{\text{RN-LA}}^{\text{primary}}$（硬保底 $w_0 \ge 0.45$），$L_1 = \mathcal{L}_{\text{NDIVE-vtx}}^{\text{Student-t}} + c_0$（移除 `ep < 3` 阶跃项），$L_2 = \mathcal{L}_{\text{cal-desat-kin}}$，$L_3 = \mathcal{L}_{\text{true-lcag-topo}} + \beta_{\text{ultra}}\mathcal{R}_{\text{ultra}} + \lambda_{\text{orth}}\|P_{\text{iso}}P_{\text{bulk}}^\top\|_F^2$；Gram 锚定仅作用于融合前局部 token（`F_si`, `st_h`），保护亚毫米微顶点拓扑且不阻碍高层分类旋转。

### 4.3 Phase-2：主任务零漂移 `Spectral-Tail-HydraLoRA` 与真形状 `INFERNO-v2`
- **绝对冻结边界与一次性前置特征缓存**：冻结全部 Stage-1 参数 $W_0$。因 Layer-0 `DifferentiablePinpointDigitizer` 物理扰动 $x^{(\pm k)}$ 作用于输入端，在 Phase-2 正式启动前对冻结下部 `80%` 编码器执行**一次性离线/内存前置提取（`torch.no_grad()`）**，缓存标称与配对 $\pm 1\sigma$ 扰动中间表示 $\big(\mathbf{H}^{(L_0)}(x^{(0)}),\, \mathbf{H}^{(L_0)}(x^{(\pm k)})\big)$（或冻结一阶 `JVP` 切向量 $\partial \mathbf{H}^{(L_0)} / \partial \nu_k$），从而在全部 Phase-2 迭代步中**零重跑下部 `80%` 编码器**，仅在顶层 `20%` 交互块上以极低算力前向传播；主任务通路（$W_0$）直接输出 `logits7, probs4, v_pv_mm, scale_pv_mm, v_sv_mm`，**在数学定理上保证 `BA4, NLL, ECE, 非-tau 味效率, 9/9 PV Pulls` 漂移恒等于 `0.0000`**。
- **Lipschitz 受限尾部旁路**：在顶层 4 个跨模态/读出块的线性层挂载秩 $r = 16$、按 4 探测区路由的非对称 `Spectral-Tail-HydraLoRA`（共享 $A^{(l)}$、零初始化 $B_m^{(l)} = \mathbf{0}$、1 步幂迭代强制 $\|\Delta W_r^{(l)}\|_2 \le 0.25$，确保初始步 $s_{\text{np}} \equiv s_\tau^{\text{Head-A}}$），优化：
  $$\mathcal{L}_{\text{Phase-2}}(\phi) = \mathcal{L}_{\text{SOPA-pAUC}}^{[0.1\%, 1\%]}(\phi) + \lambda_{\text{inf}}\mathcal{L}_{\text{Profile-INFERNO-v2}}(\phi) + \lambda_{\text{mart}}\mathcal{R}_{\text{Martingale-Tail}}(\phi) + \lambda_{\text{kl}}\mathcal{L}_{\text{KL}}(g_\phi \| s_\tau)$$
  其中 `Profile-INFERNO-v2` 彻底取消易空箱塌缩的旧 12-bin 固定直方图，改用由 `HTScoreBank` 实时锚定的**非空自适应软分位核 $K_b(s_i) = \sigma((s_i-\tau_{r,b})/\Delta^{\text{edge}}_{r,b}) - \sigma((s_i-\tau_{r,b+1})/\Delta^{\text{edge}}_{r,b+1})$**（共享边界带宽 $\Delta^{\text{edge}}_{r,b} = 0.65\min(\tau_{r,b}-\tau_{r,b-1},\,\tau_{r,b+1}-\tau_{r,b})$，保证每箱 `min_bin_bg >= 25` 且代数伸缩满足 $\sum_b K_b \equiv 1$，等价于平滑连续 KDE 密度流连续性方程），直接由预缓存顶层前向得到的配对差商 $\Delta_k g_\phi(x_i)$ 经核导数 $K'_b(s_i)$ 导出精确可微形状导数 $\partial \bar{N}_{r,b} / \partial \nu_k$，再结合 4 域精确 2t 物理产额与无偏 EMA 逆矩阵梯度估计器最小化轮廓方差 $[I^{-1}]_{\mu\mu}$，且高斯先验仅加于冗余子块（Schur 补严格保证 $I_{\text{prof}} \le I_{\text{stat}}$）。

### 4.4 零真值推理与统计闭合管线
1. 纯观测批次经 `DifferentiablePinpointDigitizer(eval_canonical=True, nu_det=0)` 执行 Provenance 单次饱和保护、`17/580 μm` SCT 涂抹 + `0.1 mm` 去重、Rényi 第 3 PE 时间清洗与 `>0.24 MIP` 暗噪安全排序。
2. `PinpointGen6UnifiedNet`（严格剔除所有真值键与 `rn_log_u7`）单次前向产出锁定的主任务预测 + `Tail-HydraLoRA` 优化后的连续尾部得分 `s_np`（`Gate-A == 0.0`, `i.i.d. <= 1e-5`, 零 `.item()` 同步）。
3. 下游 NSBI（全部参数锁定于 `Gen6-Screen r == 10`）：$M \ge 4$ 独立种子融合 $\to$ 含潜流支撑度上限收缩与逐箱 $N_{\text{eff,bin}} \ge 25$ 护栏的 `Bag5ResMLPCARLCalibrator` $\to$ `AsymmetricQuadraticMorphingRegressor` $\to$ `WhitenedQuadraticNSBIEngine`（双轨报告未修正 `raw Gate 1/2 < 1.30` 与 $Z_{0,\text{sys}}^{2\text{t}}$）。

---

## 5. 正交因果研究分支控制矩阵（一开关一假说，共 14 正交分支）

所有升级模块均对应 `Gen6Config` 中的独立开关，支持先跑通 `Gen6-P0` 洁净高速基线，率先以单因子消融证伪 **Priority-#1 全像素前端四分支（`Branch P0-A/B/C/D`）**，再逐支验证下游引擎；任一未过预设门禁的分支可无副作用回退：

| 分支标识 | `Gen6Config` 精确开关 | 承载创新（对应提案） | 硬依赖 | 关闭时的安全回退基线 |
| :--- | :--- | :--- | :---: | :--- |
| **Core-P0** | `enable_p0_clean_fixes=True` (必选) | 锁死 `0.020800×0.022800 mm` 节距（修 `geometry_p0:455`）、废除 `max_pix=2048` 截断、修 `e2[:18]`/`pmu_xy`/双饱和、`17/580μm` SCT 涂抹、`pix_parent_tid`、暗噪排序、去 `f_late`/死头 + 单反传 `EMA-FAMO` + `compile` | 无 | 无（全 Gen6 唯一合法起跑线） |
| **Branch P0-A** *(Priority #1)* | `fullpix_encoder_mode="foveapix_splitnet"` | 无损 `R3` 双表 + 零单层测角 `7×7` `SmartPixStampNet` MDN 拆簇 + 纯 PyTorch `PA-FlatFormer (4D-nD-RoPE)` + 在线射线剪切 `4×6×64×64` `Foveal-DeepCore` (`P0-PixA`) | `Core-P0` + `R3` | `"centroid_only"`（进入 `Branch C1` 或 `clean_dual_si`） |
| **Branch P0-B** *(Priority #1)* | `vertex_kink_mode="floorless_triplet_ndive2"` | 废除 `150 μm` Billoir 地板（$\sigma_{\text{reg,min}}=2.5\text{–}3.2\,\mu\text{m}$）与 `p=8 GeV` 窗 + 能量自适应 $J_{\text{stack}}$ + 共享击中 `Triplet-Kink GNN` (`64` `Sigmoid` 槽) + 材料 $X_0(z)/\lambda_I(z)$ 1p Kink + `IPT-Spec` 缝合 (`P0-PixB`) | `Branch P0-A` 或 `Core-P0` | `"legacy_billoir_150um"` / `"ptv3_maskndive"` |
| **Branch P0-C** *(Priority #1)* | `pixel_denoise_ssl_mode="edmamba_srd_pixjepa"` | `86.4K` `Pinpoint-EDmamba` (`S-SSM × X0-BD-SSM`) + 零真值 `Cross-Plane SRD` + 100% 全像素前端 `SRD-PixelJEPA/MAE`（$\sigma_{\min}=2.0\,\mu\text{m}$ Laplace + `7×7` 形态填补 + `6D` 拐折惊喜度）(`P0-PixC`) | `Core-P0` + `R3` | `"static_mip_gate"`（静态 `>0.24 MIP \|\| n_pix>=2` 门控） |
| **Branch P0-D** *(Priority #1)* | `enable_diffsensor_fullpix_bridge=True` | `PixelSD.cc` 精确 `3×3 erf` 可微 CMOS 扩散（`sim_diffusion_um` 防二次扩散）+ 同像素 `2× MIP` 叠加共训 + `Split-MCS-UOT` + `IPT-Spec` 准直桥 + `Full-Pixel → ScintOnly` 特权 `LUPI` (`P0-PixD`) | `Core-P0` + `R3` | `False`（静态数字化与标量质心融合） |
| **Branch A** | `pretrain_mode="superjepa_p0c"` | `Pinpoint-SuperJEPA` + `Pure-SSL (r==14)` + `Sophon-44` + 分域 `SIGReg` + `Tobit` + `DINOv3 Gram` (`P1`，与 `P0-C` 共享 Phase-0C 流水线) | `Core-P0` | `"none"`（等算力 scratch 对照）或 `"phase0b_clean"` |
| **Branch B1** | `fusion_mode="mcs_hgpf_uot"` | Highland-MCS 散射锥注意力 + 5 步 `FP32` 对数域 UOT/超图能量守恒粒子流 + `[Shared\|\|Unique]` `PID-CoMM` (`P2 + C-1`，开启 `P0-D` 自动升维至 `Split-MCS-UOT`) | `Core-P0` | `"clean_global_gated"`（等参对照） |
| **Branch B2** | `enable_varsurprise_lupi=True` | 3-模式 `M3-VarJEPA` 8D $\mathcal{H}_{\text{null}}$ 物理意外度 + `Si+Cal -> Cal-Only` 前景特权蒸馏 (`P3`) | `Core-P0` | `False` |
| **Branch C1** | `silicon_mode="ptv3_maskndive"` | 质心对照分支：暗噪符合门控投影 Hilbert `PTv3` + `MaskFormer` 48 径迹 / 8 顶点槽 + `FP64 NDIVE-Billoir` (`C-1`，用于与 `P0-A/B` 做等算力全像素 vs 质心对照) | `Core-P0` | `"clean_dual_si"`（向量化无循环双流硅） |
| **Branch C2** | `decay_mode="topodecay_mipart"` | 单次 `FP64 64×64` `MIParT` + 超度量 `True-LCAG` + 7 节点 `Topographs` + `CleanFastMTT-v2` + 抗淹没读出 (`C-2`) | `pix_parent_tid` | `"clean_lcag_fastmtt_v2"` |
| **Branch D1** | `mtl_head_mode="observable_film_ple"` + `optimizer="hybrid_muon_adamw"` | `Observable-FiLM` × 3-簇 `Task-PLE` + `EMA-FAMO` + `Muon/LLRD` + `2.55M WSD + K=5 OOF` + 末期 `Physics-SAM` (`P4 + D-1`) | `Core-P0` | `"clean_moe_54st"` + `adamw_wsd_famo` |
| **Branch D2** | `stage2_mode="spectral_hydralora_inferno2"` | 主任务零漂移 `Spectral-Tail-HydraLoRA` + HT `SOPA-pAUC` + 鞅尾护栏 + 无分箱 `INFERNO-v2` + `DiffDigit` (`D-2 + P6`) | `Core-P0` | `"head_a_only"`（直接部署 Stage-1 `s_tau`） |
| **Beyond-1** | `kalman_mode="brem_moliere_kalmannet"` | 4 模态跳跃-扩散 + 切向辐射锥感知 `Brem-Molière-KalmanNet` + `NAR` 步级提示 (`B5-1`) | `P0-B` / `C1` / `Core-P0` | `"clean_highland_fg"` |
| **Beyond-2** | `enable_taushell_fmpe=True` | 5D 质量壳 `OT-CFM` 逆运动学后验头 + 6 步中点/1 步蒸馏 + 生成支撑度阻尼 CARL (`P5`) | `Branch C2` | `False`（解析 `CleanFastMTT-v2`） |
| **Beyond-3** | `cal_backbone="transport_hydra"`, `decay_equiv="broken_plucker_gatr"` | $X_0/\lambda_I$ 调制双向 `Transport-Hydra` + 光锥 `FP32` `Broken-Cl(1,3)-Plücker-GATr` (`B5-2`) | `Core-P0` | `"masked_stereo_nexus"` / `"mipart"` |
