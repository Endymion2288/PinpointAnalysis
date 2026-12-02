# Pinpoint-Gen6 统一架构蓝图（`PinpointGen6UnifiedNet`）

- **文档定位**：Pinpoint-Gen6 研究蓝图 Deliverable 4（核心模型架构规范）。
- **关联文档**：
  - 上游诊断与研究提案：[01_current_architecture_and_bottleneck_audit.md](01_current_architecture_and_bottleneck_audit.md)、[02_comprehensive_literature_review.md](02_comprehensive_literature_review.md)、[03_candidate_research_proposals.md](03_candidate_research_proposals.md)。
  - 下游实验与工程落地：[05_controlled_experimental_roadmap.md](05_controlled_experimental_roadmap.md)、[06_prioritisation_and_publication_strategy.md](06_prioritisation_and_publication_strategy.md)、[07_implementation_ready_technical_design.md](07_implementation_ready_technical_design.md)。
- **核心设计原则**：
  1. **单一强模型家族模块化演进**：Stage 336/337 实证（`[已实证事实]`）表明，`E5AttnRegTwinNet` 与 `E5ZeroMHAMoENet` 在 Phase-5 `RegimeSimplexBlenderPhase5` 的全部 4 个观测域中权重均为 **`0.0%`**，且单独 4 种子 `E5-0B` 在 `r == 15` 盲测 6/8 项核心指标上击败所谓“13 模型集成”（`Full T@0.1%: 9.35% vs 9.05%`，`F30 T@0.1%: 16.09% vs 15.59%`，`2t Z0_sys: 1.1019σ vs 1.0986σ`）。Gen6 放弃低性价比异构拼盘，聚焦演进单一物理自洽家族 **`PinpointGen6UnifiedNet`**，以 $M \ge 4$ 颗**完全独立端到端（含独立预训练）**随机种子构造严格无偏的 `Gate 4` 认识论协方差。
  2. **去重收敛与正交可证伪**：将 12 项候选研究提案中功能重叠的部分收敛为三大非冗余核心引擎，所有相对 `Gen6-P0` 清洁基线的架构/训练升级均受 `Gen6Config` 正交布尔开关控制，确保任一模块均可在等参数/等算力/等数据下单独证伪，不盲目堆砌复杂度。
  3. **严格物理与盲态红线**：推理期 `Gate-A == 0.0`、单事例 `i.i.d. <= 1e-5`；前置强制修复 `Pinpoint_G4` `dbbdb51 -> 48a9e3d` 全部模拟伪影与精度泄漏（`17/580 μm` SCT 涂抹、Provenance 单次 SiPM 饱和保护、Rényi 第 3 PE 时间清洗、`>0.24 MIP` 暗噪安全排序、`pix_parent_tid` 真值谱系）；严禁触碰已退役 `r == 15` 及永久封存集 `r >= 16`（`Cal-A/Cut-B`）。

---

## 1. 整体模块化架构与提案重叠消解

### 1.1 12 项候选研究提案的三组核心收敛映射

为避免架构膨胀与功能重复，将 Deliverable 3 的 12 项提案（`P1–P6` 与 `C-1, C-2, D-1, D-2, B5-1, B5-2`）收敛至单一统一家族的无重叠模块边界：

| 重叠问题域 | 原始提案来源 | Gen6 统一模块 | 收敛逻辑与净收益 |
| :--- | :--- | :--- | :--- |
| **粒子级跨模态关联与带电/中性簇射分离** | `P2 (MCS-UOT & PID-CoMM)` + `C-1 (HGPflow)` + `C-2 (TopoDecay-MIParT)` | **`Stage III: MCS-HGPF-UOT`** + **`Stage IV: TopoDecayReasoner`** | 用统一的解析 Highland-MCS 散射锥偏置 $\log(1+d_{\text{MCS}}^2)$ 与磁场偏转外推 $d_{\text{mag}}^2$ 驱动 **5 步对数域 `FP32` 半松弛含汇点 Sinkhorn（Semi-Relaxed Dustbin Sinkhorn：源边际硬约束 $\tau_{\text{src}}=\infty$ 覆盖 64 粒子槽 + 1 噪声汇点 $e=64$，目标边际 KL 松弛 $\tau_{\text{tgt}}<\infty$，末步精确行归一）**，单次产出严格行随机能量守恒（$\sum_{e=0}^{64} \mathcal{I}_{ve} \equiv 1$，误差 $<10^{-6}$）的 `<=64` 统一物理粒子槽（显式给出中性 $\pi^0/\gamma$ 份额 $\eta_j^{\text{neu}}$ 与径迹 $E/p$），随即送入单次 `FP64 64×64` 异面线 DCA 的 `TopoDecayReasoner`；`PID-CoMM`（`[Shared \|\| Unique]`）收敛为跨模态预训练/正交约束目标。 |
| **多任务平衡、吞吐加速、无遗忘优化与缩放引擎** | `P4 (Carpe-RN-Scale)` + `D-1 (OrthoPLE-FAMO-WSD)` | **`Gen6TrainEngine`** + **`ObservableFiLM-TaskPLE`** | 用轻量 `Observable-FiLM` × 2 层 3-簇 `Task-PLE`（`Cls` / `Vtx` / `Kin-Topo`）替换浪费 50% FLOPs 且 `e2_interm` 丢 5/6 站的稠密 4-Expert MoE；用**单次反传 $\mathcal{O}(1)$ 保底 `Primary-Floored EMA-FAMO`** 彻底废除 10-pass/双反传 `PerBranchEMAGradCapper`；配合 `Muon(2D) + AdamW(1D/head, LLRD=0.85)` + `WSD`（`2.55M` 零权重流式稳态 $\to$ $K=5$ 折外 OOF 动态 `RN-LA` 冷却）+ `DINOv3 Gram` 锚定。 |
| **打破 Stage-2 冻结饱和、可微物理响应与真形状 `INFERNO`** | `P6 (DiffDigit-INFERNO)` + `D-2 (Spectral-Tail-HydraLoRA & Unbinned-Profile-NP)` | **`Gen6TailProfileStage2`** + **`DifferentiablePinpointDigitizer`** | 前端可微响应层（非对称 $e/h$ Birks、Rényi 3rd-PE 时间、全量 `16,489` 暗噪模拟 + `>0.24 MIP` 预门控、`17/580 μm` SCT 涂抹）通过 `torch.func.jvp` 或配对 $\pm 1\sigma$ 差商输出真实形状切向量，直接驱动顶层 **`Spectral-Tail-HydraLoRA`**（`0.0000` 主任务漂移）上的 **HT 双带 `SOPA-pAUC` + 鞅尾护栏 + 无分箱连续轮廓 Fisher `INFERNO-v2`**。 |

### 1.2 端到端对比架构图（E5-0B vs `PinpointGen6UnifiedNet`）

![E5-0B vs PinpointGen6UnifiedNet End-to-End Architecture](figures/fig1_e50b_vs_gen6_architecture.png)

```mermaid
flowchart TD
    RAW["Pure-Observable Input Batch (Gate-A == 0.0)\nGPU CSR Scint Bars | Si Clusters (<=4096) | Smeared Spec Hits (<=32) | o_route (B,8)"]

    subgraph P0_DIG["Layer 0: Gen6-P0 Clean Physics & Differentiable Digitizer"]
        DIG["DifferentiablePinpointDigitizer\nProvenance Single-Sat Guard | 17/580um SCT Smear + 0.1mm Dedup\nRenyi 3rd-PE Time Cleanse | Dark-Safe >0.24MIP Pre-Gate | Asym e/h Birks"]
    end

    subgraph S1_ENC["Stage I: Sub-Detector Encoders (bf16 Trunk, Zero Empty-Voxel Bias)"]
        SI_E["Silicon Encoder (active_si Compacted)\nCoincidence-Gated Projective-Hilbert PTv3 (or Clean Dual-Si)\nOut: F_si (N_act, <=4096, d_si), g_dark"]
        CAL_E["Calorimeter Encoder (All 54 Stations)\nClean DAMPEDesat + MaskedRMSNorm Stereo-Nexus / Transport-Hydra\nOut: V_cal (B, <=64, d_cal), E_hat_sub (B, <=64), st_h (B, 54, d_cal)"]
        SPEC_E["Spectrometer Encoder (10 Clean Feats, 0 Dead Zeros)\nTrue 3D (px, py, pz) + q/p + Smeared Cov\nOut: V_spec (B, <=8, d_sp)"]
    end

    subgraph S2_SLOT["Stage II: Differentiable Tracklet, Kink & Vertex Layer (fp32/fp64)"]
        MF["MaskFormer Tracklet & 8-Slot Vertex/Kink Decoder\n48 Track Slots + Dark Sink | 1 PV + 4 SV + 2 1-Prong Kink + 1 W-Int"]
        KAL["Brem-Moliere-KalmanNet (Beyond-1) / Clean Highland Filter\n4-Mode Jump-Diffusion + Tangent Cone -> p_kalman, kink_log_bf"]
        NDIVE["IEEE-FP64 Forward-Regularized NDIVE-Billoir + Plane-Z Refiner\nImplicit Diff 3x3 Cholesky -> v_hat_k (B,8,3), C_hat_k (B,8,3,3), S_L (B,8)"]
        MF --> KAL --> NDIVE
    end

    subgraph S3_ASSOC["Stage III: Particle-Level Cross-Modal Association (fp32)"]
        UOT["MCS-HGPF-UOT (Highland-MCS Cone + 5-Step Log-Sinkhorn + Dustbin)\nRow-Stochastic Energy Conservation over (48 Si + 64 Cal + 8 Spec) -> 64 Particles\nExplicit Neutral pi0/gamma Fraction eta_neu & Charged Track E/p"]
        SURP["Branch B2: M3-VarJEPA Surprise + LUPI (Si+Cal -> Cal-Only)\nOut: surprise_vec (B, 8)"]
    end

    subgraph S4_DECAY["Stage IV: Decay Graph, Clean Kinematics & Anti-Drowning Readout"]
        TOPO["TopoDecayReasoner (MIParT / Optional Broken-Cl(1,3)-GATr)\nSingle-Pass FP64 64x64 Skew-DCA -> Ultrametric True-LCAG (pix_parent_tid)\n7-Node Topographs (PV-had, l-prim, tau, D1, D2, gamma, W)"]
        KIN["CleanFastMTT-v2 (Multi-Prong, Zero-Double-Count, Asym Jacobian)\n+ Fixed 3D NOMAD | Optional Beyond-2: 5D TauShell-FMPE"]
        READ["Anti-Drowning Orthogonal Readout [z_iso || z_bulk || z_kin]\n+ Observable-FiLM x 2-Layer 3-Cluster Task-PLE (Cls | Vtx | Kin-Topo)"]
        TOPO --> KIN --> READ
    end

    subgraph S5_HEADS["Stage V: Immutable Main Heads (W0) & Zero-Drift Tail Bypass"]
        MAIN["Stage-1 Immutable Heads (W0 Frozen in Phase-2)\nlogits7, probs4, s_tau, proc5_logits, charm_logit, v_pv_mm, scale_pv_mm, v_sv_mm"]
        TAIL["Phase-2 Spectral-Tail-HydraLoRA Bypass (r=16, ||dW||_2 <= 0.25)\nTrained via HT SOPA-pAUC + Martingale Guard + Unbinned INFERNO-v2 -> s_np"]
    end

    RAW --> DIG
    DIG --> SI_E
    DIG --> CAL_E
    DIG --> SPEC_E
    SI_E --> MF
    NDIVE --> UOT
    CAL_E --> UOT
    SPEC_E --> UOT
    UOT --> SURP
    UOT --> TOPO
    SURP --> READ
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
    L0["Level 0: Raw Hits\nSi Pixels (20.8x22.8 um)\nScint Bars (10.5 mm, 54 st)\nSmeared Spec (17/580 um)"]
    L1["Level 1: Dark-Safe Clusters\n>0.24 MIP Priority Gate\nMaskedRMSNorm Desat Bars\n0.1 mm Dedup Spec Hits"]
    L2["Level 2: Tracklets & Sub-Showers\n48 Soft Si Tracklets + Dark Sink\n64 3D Cal Sub-Showers (All 54 St)\n8 Smeared Spec Tracks"]
    L3["Level 3: Unified Particle Tokens\nMCS-HGPF-UOT Energy-Conserving\n64 Particles (e/brem, mu, h+-, pi0/gamma)\n+ 1 Dustbin Sink"]
    L4["Level 4: Soft Vertices & Kinks\nFP64 NDIVE-Billoir (8 Slots)\nPV + 4 Multi-Prong SV\n+ 2 1-Prong Kink + 1 W-Int"]
    L5["Level 5: True-LCAG Decay Graph\nUltrametric 7-Class Tree\n7-Node Topographs (tau vs D1/D2 vs l-prim)\nCleanFastMTT-v2 + 3D NOMAD"]
    L6["Level 6: Event & Tail Inference\nAnti-Drowning [z_iso || z_bulk || z_kin]\nTask-PLE Main Heads (0.0000 Drift)\nTail-HydraLoRA + Unbinned INFERNO-v2"]

    L0 -->|"Dark-Safe Sort + SCT Smear"| L1
    L1 -->|"Projective PTv3 + MaskFormer\nStereo-Nexus / Hydra"| L2
    L2 -->|"Highland-MCS Cone\n5-Step Log-Sinkhorn OT"| L3
    L2 -->|"Implicit Diff 3x3 Cholesky\nBrem-KalmanNet Cov"| L4
    L3 -->|"Single FP64 64x64 DCA\nMIParT / Plucker-GATr"| L5
    L4 -->|"Flight S_L & IP_sig"| L5
    L5 -->|"Isolation Gate + FiLM-PLE"| L6
```

该层级直击 `01_current_architecture_and_bottleneck_audit.md` 查明的四级物理信息损失：
1. **前端截断防崩塌（Level 0 → Level 1）**：在 `48a9e3d` `PixDark = 1e-5` 产生 `16,489` 暗像素/事例（`~8,200` 过 `0.00036 MeV` 阈值）时，按 `>0.24 MIP` 优先键排序与跨层射影符合门控 $g_i^{\text{dark}}$ 保证真实 `~1.0 MIP` 信号簇保留率 `>99.5%`；同时强制执行 `17/580 μm` SCT 涂抹、`0.1 mm` 去重与 Provenance 单次 SiPM 饱和守卫。
2. **消除硬锥截断与跨层混池（Level 1 → Level 2）**：用 `active_si` 活性压缩的投影 Hilbert `PTv3` + `MaskFormer` 48 软径迹槽替代 39 层 Python 循环固定 `8 GeV` 锥（`extract_tracklets_gpu`）、断链 `384` 点 `ACORN` 及 `45 mm` 截断/1D 混池 `Stream B`；量能器端用支持集 `MaskedRMSNorm2D` 根除空体素偏置并输出全 `54` 站（修复 `e2_interm` `[:18]` 失明）的 `<=64` 局部 3D 子簇。
3. **建立粒子级跨探测器空间对应（Level 2 → Level 3 & Level 4）**：`MCS-HGPF-UOT` 解析积分 `108` 块钨板（`154.11 X_0`）计算 Highland 散射协方差与 `B_x = 0.57 T` 磁场偏转抛物线，在 `FP32` 对数域 5 步半松弛含汇点 Sinkhorn（源端行约束精确 $\tau_{\text{src}}=\infty$、目标端 KL 松弛 $\tau_{\text{tgt}}<\infty$，末步显式行归一保 $\sum_{e=0}^{64}\mathcal{I}_{ve}\equiv 1$）下显式分离带电径迹 $E/p$ 与伴生中性 $\pi^0/\gamma$ 电磁簇（解决 $\tau \to \pi^\pm n\pi^0\nu / e\nu\bar{\nu}$ vs $W^{184}$ charm 混淆）；`FP64` 隐式微分 `NDIVE-Billoir` 保留接近物理极限的 PV 精度（`0.157 mm` XY），并将梯度直接贯通至 8 个结构化顶点/1-Prong Kink 软槽。
4. **恢复真实衰变谱系与抗簇射淹没（Level 3/4 → Level 5 → Level 6）**：补齐 CSR 缺失的 `pix_parent_tid` 后，单次 `FP64 64×64` 异面线 DCA（比 `E5-0B` 两次 `96×96` 省 `78%` FP64 算力）驱动超度量三角不等式 `True-LCAG` + 7 节点竞争母粒子 `Topographs`；`CleanFastMTT-v2` 聚合全多叉带电+中性子体并扣除已关联反冲（彻底消除 $p_T$ 双重计数与错误对称高斯惩罚）；最终经正交隔离读出 $[\mathbf{z}_{\text{iso}} \,\|\, \mathbf{z}_{\text{bulk}} \,\|\, \mathbf{z}_{\text{kin}}]$ 阻断高多重度 DIS 强子簇射稀释单根弱衰变径迹。

### 2.2 E5-0B 全模块 Keep / Fix / Redesign / Remove 处置总表

| `src/analysis/flavour/gen5/` 模块与精确位置 | E5-0B 实测参数 | 处置裁决 | Gen6 精确演进路径 |
| :--- | ---: | :---: | :--- |
| `geometry_p0.py:47-103` | — | **Keep + Fix** | 保留 P0 Z 校正；**强制激活** `TRACKER_SIGMA_X_MM=0.58`, `TRACKER_SIGMA_Y_MM=0.017`，新增 72 探测面物质预算表 `(72, 3)`（$\Delta z, \Delta X/X_0, \Delta L/\lambda_I$）。 |
| `fast_rdf_extractor.hpp:994,1027,1160-1188` & `build_csr_cache_rdf.py:445-447` | — | **Fix** | 增加 `mc_provenance_flag` 杜绝 `48a9e3d` 二次饱和（`9,102.5 PE` 误封顶）；导出 `pix_parent_tid`/`pix_parent_pdg`/`sig44_label`；启用 `>0.24 MIP` 暗噪优先排序与 `0.1 mm` 谱仪去重。 |
| `calorimeter_desat.py:691,1100-1450` (`DAMPEDesat` + `NOMAD`) | `828,534` | **Keep + Fix** | 保留 Tobit 去饱和核；**剥离 `dt_rel > 2.5 ns` `f_late` 伪影通道**；修复 `L1293` 读 `"spec_feat"` 恢复非零 3D `(pmu_x, pmu_y, pmu_z)`。 |
| `phase2/ec2_spconv_lca.py:136-410` (`SpConvNuGraph2CalEncoder`) | `1,375,604` | **Redesign** | 替换 mask 前 `GroupNorm(8,C)` 为零空体素偏置 `MaskedRMSNorm2D`；输出全 `54` 站 `st_h` + `<=64` 局部 3D 子簇；Branch Beyond-3 可切换 $X_0/\lambda_I$ `Transport-Hydra`。 |
| `silicon_tracker.py:541-960` & `ec2_spconv_lca.py:462-598` & `unified_spconv_moe_pvsi.py:1148-1308` (`ACORN`, `extract_tracklets_gpu`, `Stream B`) | `510,253` | **Redesign** | `Gen6-P0` 保留向量化修复基线；Branch C1 以**符合门控投影 Hilbert `PTv3` + `MaskFormer` 48 软径迹槽 + 暗噪汇点**彻底替代 39 层 Python 循环硬锥、断链 384 点 ACORN 与 1D 混池 Stream B。 |
| `silicon_tracker.py:1240-1560` (`HighlandKalmanFactorGraph`) | `141,832` | **Upgrade** | 默认保留校准接口；Branch Beyond-1 升级为 4 模态非高斯跳跃-扩散 **`Brem-Molière-KalmanNet`**（`~0.65M`，分离 `2.85 X_0`/步厚钨板电子韧致辐射与 1-prong $\tau$ Kink）。 |
| `silicon_tracker.py:1565-1820` (`DifferentiablePVSVFitter` + `Plane-Z`) | `80,993` | **Keep + Upgrade** | 保留近饱和 `FP64 Billoir` 与 `Plane-Z` 几何核；升级为 **Forward-Regularized `NDIVE-Billoir`**（3×3 Cholesky 隐式微分 + 8 槽 PV/SV/1-Prong Kink）。 |
| `unified_spconv_moe_pvsi.py:154-495` (`RecoilWeakDecayLCAGV3` + `FastMTT_4d`) | `478,092` | **Redesign** | 修复 `pix_parent_tid` 后扩至 `64` 多模态粒子槽的**超度量 `True-LCAG` + 7 节点 `Topographs`**；用零双计数多体非对称 Jacobian **`CleanFastMTT-v2`**（Beyond-2 可叠加 5D `TauShell-FMPE`）替代破损 `FastMTT_4d`。 |
| `ec2_spconv_lca.py:603-715` (`GatedResidualMultimodalFusion`) | `1,068,112` | **Remove & Replace** | **彻底移除** `3×256d` 全局盲池化融合；替换为 **`MCS-HGPF-UOT`** 粒子级跨模态散射锥关联与带电/中性分解。 |
| `unified_spconv_moe_pvsi.py:2115-2285` (`Observable Top-2 MoE`) | `1,576,872` | **Fix → Redesign** | `Gen6-P0` 修复 `e2_interm` `[:18]` 截断；核心 Gen6 升级为 **`Observable-FiLM` × 2 层 3-簇 `Task-PLE`**，正交隔离区域适应与任务梯度。 |
| `unified_spconv_moe_pvsi.py:1586-1632` (`sally_head`) | `68,115` | **Remove** | **彻底删除**（回归启发式/观测量冗余代理且 Phase-5 NSBI 零引用）；清理 `spec_feat` 14 死零列与 `global_feat` 9 死零列。 |
| `phase4/phase0b_relational_pretrain.py` (`Phase-0B`) | `289,133` | **Redesign** | 升级为 **Phase-0C `Pinpoint-SuperJEPA + PID-CoMM`**：原生混批 `Pure-SSL (r==14, 252k)`、零泄漏在线重算掩码、分域 `SIGReg`、Tobit 能量填补、Sophon-44 与 `DINOv3 Gram` 微调锚定。 |
| `losses_and_health.py` (`PerBranchEMAGradCapper`) & `rn_la_and_stage2.py:1433-1486` | — | **Remove & Replace** | **彻底删除** 10-pass 与 7/8 步双次 `.backward()`；替换为单次反传 $\mathcal{O}(1)$ **`Primary-Floored Stratified EMA-FAMO`**。 |
| `rn_la_and_stage2.py:134-262` (`RN-LA`) & `nsbi_phase5_closure.py` (`NSBI/CARL`) | — | **Keep + Harden** | 严格保留 Theorem 3.1 `RN-LA` 与 `WhitenedQuadraticNSBIEngine`；补全分段动态偏移、$K=5$ OOF 挖掘、生成支撑度阻尼与逐箱 $N_{\text{eff,bin}} \ge 25$ 护栏闭合未修正 `raw Gate 1/2 < 1.30`。 |
| `rn_la_and_stage2.py:636-931` (`StratumRoutedNPHeadV3`) & `tail_dro_inferno.py` (`INFERNO`) | `149,990` | **Redesign** | 替换 100% 冻结（`+0.00 pp`）与半失效 12-bin `INFERNO` 为主任务零漂移 **`Spectral-Tail-HydraLoRA` + HT `SOPA-pAUC` + 鞅尾护栏 + 无分箱连续轮廓 `INFERNO-v2`**。 |
| `phase5/models_phase5.py` (`E5AttnRegTwinNet`, `E5ZeroMHAMoENet`) | `~16.1M` | **Remove** | **废弃 `0.0%` 权重异构拼盘**，算力集中服务于 `PinpointGen6UnifiedNet` 单一家族的 $M \ge 4$ 独立端到端种子。 |

---

## 3. 精确张量规格、数值精度分层与三档嵌套缩放预算

### 3.1 模块连接张量维度、精度与物理单位总表

| 阶段 / 张量名 | 精确 Shape | 强制精度 Dtype | 物理单位与数值域 | 稳定性与反泄漏约束 |
| :--- | :--- | :---: | :--- | :--- |
| `pix_xyz_mm` | `(B, L_p, 3)` | `float32` | `mm`（已校 Z 偏移；`L_p` 对齐 8 档静态桶 `<=4096`） | 禁 `bf16`（5 $\mu$m 相对 500 mm 需 $\ge 17$ bit 尾数） |
| `pix_edep_mip`, `pix_n_pix`, `pix_plane` | `(B, L_p)` | `float32 / uint8 / uint8` | `MIP` / 像素数 / `0..14` | 前端 `>0.24 MIP` 排序键防 `PixDark=1e-5` 溢流 |
| `scint_pe_grid`, `scint_time_grid` | `(B, 2, 54, 40)` | `float32`（GPU 端散射） | `PE` $\in [0, 14400]$ / Rényi 清洗时间 `ns` | `mc_provenance_id` 禁二次饱和；剥离 `f_late` 伪影 |
| `spec_hits_smeared`, `spec_feat_clean` | `(B, 32, 6)`, `(B, 10)` | `float32` | `mm, rad, GeV^-1`（`0.58/0.017 mm` 涂抹 + `0.1 mm` 去重） | 0 死零列；恢复真实 3D `(pmu_x, pmu_y, pmu_z)` |
| `F_si`, `g_dark` | `(N_act, L_p, d_si)`, `(N_act, L_p)` | `bf16` / `fp32` | 硅点云特征 / 暗噪抑制门 $\in (0, 1)$ | `active_si` 活性压缩（`ScintOnly` 0 FLOPs） |
| `V_cal`, `E_hat_sub`, `st_h` | `(B, 64, d_cal)`, `(B, 64)`, `(B, 54, d_cal)` | `bf16` / `fp32` / `bf16` | 3D 子簇特征 / 退饱和能量 `MeV` / 全 54 站状态 | `MaskedRMSNorm2D` 仅统计有效单元，空体素恒 `0` |
| `T_si`, `trk_state_0`, `trk_cov_0` | `(N_act, 48, d_si)`, `(N_act, 48, 5)`, `(N_act, 48, 4, 4)` | `bf16` / `fp32` / **`fp64`** | 48 软径迹槽 / `(x,y,tx,ty,ln(1/p))` / 协方差 `mm^2, rad^2` | Cholesky 下三角严格正定参数化 |
| `v_hat_k`, `C_hat_k`, `S_L` | `(B, 8, 3)`, `(B, 8, 3, 3)`, `(B, 8)` | **`float64`** | 8 顶点槽（`PV, 4*SV, 2*1pKink, W`）`mm, mm^2` | 钨板厚度先验 $\Lambda_{\text{prior}}$ 防前向共线奇异 |
| `uot_incidence` ($\mathcal{I}_{ve}$), `eta_neu` | `(B, <=120, 65)`, `(B, 64)` | **`float32`** | 半松弛含汇点行随机传输阵 ($\sum_{e=0}^{64} \mathcal{I}_{ve} \equiv 1$) / 中性份额 | `@autocast(enabled=False)` 对数域 5 步半松弛 Sinkhorn ($\tau_{\text{src}}=\infty, \tau_{\text{tgt}}<\infty$) + 精确行归一 |
| `Z_part`, `part_p4_gev`, `part_pid` | `(B, 64, d_fuse)`, `(B, 64, 4)`, `(B, 64, 6)` | `bf16` / `fp32` / `fp32` | 64 统一粒子槽（含中性 $\pi^0/\gamma$ 与 $\mu$）/ `GeV` | 单次 `64×64` FP64 异面线 DCA（省 78% FP64 算力） |
| `true_lcag_logits`, `topograph_probs` | `(B, 64, 64, 7)`, `(B, 64, 7)` | `float32` | 7 类超度量真谱系 / 7 竞争潜母节点归属 | 训练期用真 `pix_parent_tid`；推理期零真值 |
| `fastmtt_v2_feat`, `surprise_vec` | `(B, 8)`, `(B, 8)` | `float32` | 多体去重 $m_{\text{vis}}, m_T, \ell_{\text{Jac}}, \cos\phi$ / 8D $\mathcal{H}_{\text{null}}$ 意外度 | 单边非对称 Jacobian 质量壳，无对称高斯惩罚 |
| `logits7`, `probs4`, `s_tau`, `s_np` | `(B, 7)`, `(B, 4)`, `(B,)`, `(B,)` | **`float32`** | 对数几率 / 概率 / Stage-1 & Stage-2 尾部统计量 | `rn_log_u7` 推理期严格剥离（`Gate-A == 0.0`） |

### 3.2 三档嵌套 IsoFLOP 缩放规格预算（`8.0M / 18.5M / 32.0M`）

扩容参数**定向倾斜给高空间瓶颈**（跨模态粒子流关联、硅点云/衰变图、量能器纵深），对近饱和模块（`NDIVE-Billoir` 几何核、`Spectrometer`、`DAMPEDesat`）保持紧凑宽度防止过拟合：

| 规格档位 | 隐维 `(d_si, d_cal, d_fuse)` | 深度 `(PTv3/Cal, Assoc, Topo, PLE)` | 骨干参数量（+Phase-2 LoRA） | 单事例 GFLOPs（实测前标 `未测量` / 工程估算） | H100 MIG (`B=256, bf16+compile`) 峰值 VRAM / 吞吐（工程估算） | `2.55M×5 + 800k×4` 单种子墙钟（工程估算） |
| :--- | :---: | :---: | ---: | :---: | :---: | :---: |
| **`Gen6-S`**（等参对照） | `(128, 128, 256)` | `(2, 2, 2, 2)` | **`~8.0M`** (`+0.32M`) | 未测量（估 `~0.65`） | `~11.5 GB` / `~1,100 evt/s` | `~4.0 GPU-h` |
| **`Gen6-M`**（主力旗舰） | `(192, 192, 384)` | `(4, 3, 3, 2)` | **`~18.5M`** (`+0.42M`) | 未测量（估 `~1.55`） | `~18.0 GB` / `~750 evt/s` | `~5.9 GPU-h` |
| **`Gen6-L`**（缩放上限） | `(256, 256, 512)` | `(6, 4, 4, 2)` | **`~32.0M`** (`+0.58M`) | 未测量（估 `~2.85`） | `~26.5 GB` / `~480 evt/s` | `~9.2 GPU-h` |

> **实测口径要求**：进入 Stage G6-0 后，必须由 `eval_and_profile.py` 调用 `torch.utils.flop_counter.FlopCounterMode` 与 `torch.cuda.max_memory_allocated()` 实测并覆写上述估算项。

---

## 4. 三阶段训练流水线、梯度/Lipschitz 边界与零真值推理流

![Pinpoint-Gen6 Three-Phase Training and Zero-Drift Tail Adaptation](figures/fig3_three_phase_training_and_tail_adaptation.png)

```mermaid
flowchart TD
    subgraph PH0["Phase-0C: Teacher-Free Hybrid Pretraining (Gen6-Train + Pure-SSL r==14)"]
        P0_DATA["Mixed Batch (B=256): 192 Labeled MC (r=0..9) + 64 Unlabeled Pure-SSL (r=14)"]
        P0_OBJ["Zero-Leakage Masked SuperJEPA (online recompute v_anchor/o_route)\n+ Regime-SIGReg + Tobit Censored Infilling + PID-CoMM (Shared||Unique)\n+ Sophon-44 Decay Signatures + True pix_parent_tid LCAG + LUPI Si->Cal"]
        P0_OUT["Save Independent Pretrained Trunk theta_pre (M >= 4 Independent Seeds)\nDiscard All Pretrain Heads; Freeze theta_pre as DINOv3 Gram Teacher"]
        P0_DATA --> P0_OBJ --> P0_OUT
    end

    subgraph PH1["Phase-1: Full-2.55M WSD Streaming + K=5 OOF Cooldown RN-LA"]
        P1_STAB["Stage 1A (Warmup 5% + Stable 75%): Full 2.55M Streaming (w_HT == 1.0, rn_log_u7 == 0)\nSingle-Backward O(1) Primary-Floored EMA-FAMO + Muon(2D)/AdamW(LLRD=0.85)\n+ DINOv3 Physics-Gram Anchoring (on Pre-Fusion Tokens)"]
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

### 4.1 Phase-0C：无教师混合预训练（`Gen6-Train + Pure-SSL r==14`）
- **数据混批**：每批 `B = 256` 由 `192` 例 `Gen6-Train (r in 0..9)` + `64` 例零真值 `Gen6-Pure-SSL (r == 14)` 构成（`r == 14` 中含硅事例做 `3×` 分层过采样，分域 `SIGReg` 免疫先验偏移）。
- **零掩码泄漏硬契约**：对激活硅层（$N_{\text{pl}} \ge 4$ 时随机遮 1–2 非首层）与量能器站块（$N_{\text{st}} \ge 6$ 时遮 4–8 连续站）执行掩码后，**强制在可见击中子集 $\Pi_M(\mathcal{X})$ 上在线重算 `v_anchor_mm`、`o_route` 与所有派生摘要**；掩码预测流经 Sonata 相对坐标化，彻底消除绝对 3D 坐标捷径与 `675 μm` 空间下限。
- **目标函数**（全主干可训练、零 EMA 教师、单次反传）：
  $$\mathcal{L}_{\text{Phase-0C}} = \frac{1}{B}\sum_{i=1}^B \Big[ m_i^{\text{lab}} \big(\mathcal{L}_{\text{phys-rel}}^{(i)} + 0.40\,\mathcal{L}_{\text{Sophon-44}}^{(i)} + 0.25\,\mathcal{L}_{\text{UOT-PF}}^{(i)}\big) + \omega_i^{\text{tail}}\big(\mathcal{L}_{\text{JEPA}}^{(i)} + 0.25\,\mathcal{L}_{\text{Tobit}}^{(i)}\big) + 0.50\,\mathcal{L}_{\text{PID-CoMM}}^{(i)} + 0.20\,\mathbb{I}_{\text{has\_si}}^{(i)}\mathcal{L}_{\text{LUPI}}^{(i)} \Big] + 0.08\,\mathcal{L}_{\text{SIGReg}}^{\text{regime}}$$
- **种子独立性硬契约**：$M \ge 4$ 颗进入下游评估与 `Gate 4` 的种子，必须各自从独立随机初始化跑完 Phase-0C，严禁复用单一预训练检查点。预训练完成后丢弃全部预训练头，冻结 `theta_pre` 作为 Phase-1 的 `DINOv3` Gram Teacher。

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

## 5. 正交因果研究分支控制矩阵（一开关一假说）

所有升级模块均对应 `Gen6Config` 中的独立开关，支持先跑通 `Gen6-P0` 洁净高速基线，再以严格单因子消融逐支证伪，任一未过预设门禁的分支可无副作用回退：

| 分支标识 | `Gen6Config` 精确开关 | 承载创新（对应提案） | 硬依赖 | 关闭时的安全回退基线 |
| :--- | :--- | :--- | :---: | :--- |
| **Core-P0** | `enable_p0_clean_fixes=True` (必选) | 修复 `e2[:18]`、`pmu_xy`、双饱和、`17/580μm` SCT 涂抹、`pix_parent_tid`、暗噪排序、去 `f_late`/死头 + 单反传 `EMA-FAMO` + `compile` | 无 | 无（全 Gen6 唯一合法起跑线） |
| **Branch A** | `pretrain_mode="superjepa_p0c"` | `Pinpoint-SuperJEPA` + `Pure-SSL (r==14)` + `Sophon-44` + 分域 `SIGReg` + `Tobit` + `DINOv3 Gram` (`P1`) | `Core-P0` | `"none"`（等算力 scratch 对照）或 `"phase0b_clean"` |
| **Branch B1** | `fusion_mode="mcs_hgpf_uot"` | Highland-MCS 散射锥注意力 + 5 步 `FP32` 对数域 UOT/超图能量守恒粒子流 + `[Shared\|\|Unique]` `PID-CoMM` (`P2 + C-1`) | `Core-P0` | `"clean_global_gated"`（等参对照） |
| **Branch B2** | `enable_varsurprise_lupi=True` | 3-模式 `M3-VarJEPA` 8D $\mathcal{H}_{\text{null}}$ 物理意外度 + `Si+Cal -> Cal-Only` 前景特权蒸馏 (`P3`) | `Core-P0` | `False` |
| **Branch C1** | `silicon_mode="ptv3_maskndive"` | 暗噪符合门控投影 Hilbert `PTv3` + `MaskFormer` 48 径迹 / 8 顶点(含 1p Kink) 槽 + `FP64 NDIVE-Billoir` (`C-1`) | `Core-P0` | `"clean_dual_si"`（向量化无循环双流硅） |
| **Branch C2** | `decay_mode="topodecay_mipart"` | 单次 `FP64 64×64` `MIParT` + 超度量 `True-LCAG` + 7 节点 `Topographs` + `CleanFastMTT-v2` + 抗淹没读出 (`C-2`) | `pix_parent_tid` | `"clean_lcag_fastmtt_v2"` |
| **Branch D1** | `mtl_head_mode="observable_film_ple"` + `optimizer="hybrid_muon_adamw"` | `Observable-FiLM` × 3-簇 `Task-PLE` + `EMA-FAMO` + `Muon/LLRD` + `2.55M WSD + K=5 OOF` + 末期 `Physics-SAM` (`P4 + D-1`) | `Core-P0` | `"clean_moe_54st"` + `adamw_wsd_famo` |
| **Branch D2** | `stage2_mode="spectral_hydralora_inferno2"` | 主任务零漂移 `Spectral-Tail-HydraLoRA` + HT `SOPA-pAUC` + 鞅尾护栏 + 无分箱 `INFERNO-v2` + `DiffDigit` (`D-2 + P6`) | `Core-P0` | `"head_a_only"`（直接部署 Stage-1 `s_tau`） |
| **Beyond-1** | `kalman_mode="brem_moliere_kalmannet"` | 4 模态跳跃-扩散 + 切向辐射锥感知 `Brem-Molière-KalmanNet` + `NAR` 步级提示 (`B5-1`) | `C1` 或 `Core-P0` | `"clean_highland_fg"` |
| **Beyond-2** | `enable_taushell_fmpe=True` | 5D 质量壳 `OT-CFM` 逆运动学后验头 + 6 步中点/1 步蒸馏 + 生成支撑度阻尼 CARL (`P5`) | `Branch C2` | `False`（解析 `CleanFastMTT-v2`） |
| **Beyond-3** | `cal_backbone="transport_hydra"`, `decay_equiv="broken_plucker_gatr"` | $X_0/\lambda_I$ 调制双向 `Transport-Hydra` + 光锥 `FP32` `Broken-Cl(1,3)-Plücker-GATr` (`B5-2`) | `Core-P0` | `"masked_stereo_nexus"` / `"mipart"` |
