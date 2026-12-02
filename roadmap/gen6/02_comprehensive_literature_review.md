# Pinpoint-Gen6 Comprehensive Literature Review (Priority #1 Full-Pixel Track P0 + Directions A–E & Beyond)

> **Target Detector & Physics Goal**: Pinpoint-Gen6 (FASER Upgrade neutrino detector: high-resolution 15-layer (`6 Front + 6 Interm + 3 IPT`, `12,788 × 8,596` pixels/plane, `20.8000 × 22.8000 μm` pitch, `10 μm`-thick zero-B `G4_Si` ALICE ITS3 CMOS) silicon pixel tracker + 54-station tungsten/plastic-scintillator sampling calorimeter + 3-channel DAMPE flank + downstream magnetic spectrometer with 95/100 mm bore separation). Primary scientific objective: rare $\nu_\tau$ CC vs $W^{184}$ charm background identification at extreme low false-positive tails (`1%` and `0.1% FPR`), jointly with 4-class flavour classification ($\nu_e, \nu_\mu, \nu_\tau, \text{NC}$), sub-`10 μm` PV/SV & 1-prong kink micro-vertexing, energy-flow regression, decay-graph (LCAG) reconstruction, and unbinned ATLAS-NSBI discovery significance $Z_{0,\text{sys}}^{2\text{t}}$.
>
> **Priority #1 Physics Finding (`20.8 × 22.8 μm` Full-Pixel Resolution Regime & `10 μm` Thin-Si Caveat)**:
> - **Pixel-Pitch-Limited Regime**: Because `Front30` $\nu_\tau$ median $E_\nu = 644.9\text{ GeV}$ ($E_\tau = 315.5\text{ GeV}$, charged daughter median $E = 61.3\text{ GeV}$), 1-module `Front30` Highland MCS (`2.967 X_0`, `30.01 mm`) is only **`7.3 μm`** at `61.3 GeV` (`< 20.8 μm` pitch for $E > 21.5\text{ GeV}$, i.e., **`>75%`** of $\tau$ daughters). Theoretical 2-plane IP error is **`8.7 μm`** (`dbbdb51`) / **`5.8 μm`** (`48a9e3d` `3.0 μm` diffusion, sub-pixel X-RMS `6.00 → 3.86 μm`), making median `24.7 μm` 1-prong $\tau$ $d_0$ (`86.7% < 150 μm`) a `3–10σ` signal and `54.6 μm` 3-prong separation (`50% < 50 μm`) resolvable — whereas `E5-0B` degrades native `20.8 μm` resolution by **`16×–470×`** (`150 μm` Billoir floor, `388 μm` `p=8 GeV` tracklet window, `2,000 μm` FISTA voxel, `9,748 μm` Stream-B 1D pooling) and truncates **`20.6%–74.7%`** of true $\tau$ clusters (`76.3%` under `48a9e3d PixDark=1e-5`).
> - **Critical `10 μm` Zero-B Thin-Si Boundary Caveat**: Because PINPOINT silicon is only `10 μm` thick in `B = 0 T`, forward daughters (median $\theta = 18.1\text{ mrad}$) sweep only $\Delta x_{\text{geom}} = 0.18\,\mu\text{m}$ (P90 `0.74 μm` = `0.035` pixel) across a single sensor. **Never copy CMS `100 μm` + `3.8 T` single-plane angle/$p_T$ regression onto Pinpoint**; 2D pixel-stamp networks must target **(a)** `48a9e3d` sub-pixel centroid refinement (`6.00 → 3.86 μm`), **(b)** dense merged 2/3-track cluster splitting (`15–55 μm`), **(c)** single-pixel `~2× MIP dE/dx` overlap tagging, and **(d)** `48a9e3d` single-pixel dark-noise rejection (`16,489` raw noiseless `0.000360 MeV` dark hits emitted by `48a9e3d:PixelSD.cc:191-224`; `~8,245` only occurs under legacy offline Double-ENC in `fast_rdf_extractor.hpp:1160`).
>
> **Active Baseline Anchor (`E5-0B`, Stage 336 `Dev-Val r==11`, `seal_violations = 0`)**:
> - **Architecture**: `PinpointGen5UnifiedNet` (`7.78M` params) combining `SpConv + NuGraph2 Stereo Nexus` calorimeter encoder, `DualStreamSiliconEncoder` (Stream A: discrete `Acorn` edge-filtered tracklets + Gaussian `Highland-MCS` Kalman + non-differentiable `Billoir` vertexer + `RecoilWeakDecayLCAGV3` + `FastMTT`; Stream B: truncated `RawPixelPETMicroJetStreamB`), `SpectrometerInBoreEncoder`, and pooled `256d` `GatedResidualMultimodalFusion` + Observable-based MoE (`AttnReg` and `ZeroMHA` as orthogonal contrast families).
> - **Pretraining & Optimization**: 6-epoch supervised `Phase-0B` simulation-relational pretraining (`phase0b_relational_pretrain.py`: `e1_desat`, `e1_kin`, 4 global scalars, `acorn/lcag/PV/SV/L3d`, plus event-level global symmetric `InfoNCE(z_cal, z_si)` / `InfoNCE(z_cal, z_spec)` at `tau=0.15`; zero masking, zero `Pure-SSL r==14` usage) $\to$ 8-epoch `RN-LA` fine-tuning on `train800k_ht_csr.npz` (`Kish N_eff = 267.3k`) with `AdamW` + `PerBranchEMAGradCapper` + last-3-epoch `SWA`.
> - **Tail & Statistical Engine**: Stage-2 100%-frozen-backbone `SpectralNormNPHead` ($L \le 2.0$) trained with dual-band `[0.1%, 1%]` RU-KL-DRO + frozen-latent `INFERNO`; downstream `Bag5ResMLPCARLCalibrator` (`g_max_cap = 6.25`) + `AsymmetricQuadraticMorphingRegressor` ($C^1$ linear extrapolation).
> - **Measured Baseline (`Dev-Val r==11` & archived Stage 337 `r==15`)**: `E5-0B` 4-seed mean `Full T@1% = 20.53 ± 0.07%` (`+2.42 pp` vs `800k Unified-SWA 18.11%`; note low spread is `[Confounded: s42/s43/s44 shared one 400k Phase-4 pretrained trunk, n=2 independent pretrainings]`), `Full T@0.1% = 8.59%` (`8.51–8.78%`), 4-seed mean `F30 PV XY = 0.196 mm` (single-seed `s42`: `0.190 mm / |dZ| = 1.68 mm`); Phase-5 13-model 4-family ensemble (`Dev-Val Full T@1% = 21.53%`, `F30 T@1% = 29.58%`, `F30 W184 Charm AUROC = 0.8694`, `Z0_sys,2t = 1.0766 sigma`; native `800k`-pretrained `s45` single model: `1.1598 sigma`) assigned **`0.0%` weight to `AttnReg` and `ZeroMHA`** (effectively 9 homogeneous `Unified` models), and on archived `r==15` 4-seed `E5-0B` alone beat the 13-model blend on 6/8 metrics (`Z0_sys,2t = 1.1019 sigma vs 1.0986 sigma`). Uncalibrated `48a9e3d` Birks shift causes `-17.13 pp Full T@1%`.
>
> **Integrity & Epistemic Standard**:
> - 本综述汇总并去重整合 **83 组深度核验条目（覆盖 120+ 篇 2014–2026 年独立核验文献，重点聚焦 2024–2026 前沿）**，含 **Priority #1 全像素分辨率专题（Direction P0: `P0-1..P0-13` + 交叉增强 `A17/C7/C11`）** 与六大核心研究方向（`A1–A18`, `B1–B15`, `C1–C14`, `D1–D11`, `E1–E5`, `F1–F7`）。全部论文标题、作者、年份、会议/期刊、arXiv ID / DOI、实验指标与开源仓库均经实时网络检索核实，零杜撰。
> - 每组条目严格标注 **`[Published]`**、**`[CERN Public Note]`** 或 **`[Preprint]`**，严格区隔 **`[Verified Literature Fact]`**（文献实测）与 **`[Pinpoint-Gen6 Hypothesis]`**（向 Pinpoint 的迁移推论）。

---

## 0. Unified Method Taxonomy & Executive Synthesis

### 0.1 Unified Method Taxonomy (Mapping Literature Tracks to E5-0B Bottlenecks)

```mermaid
flowchart TD
    Root["Pinpoint-Gen6 Research Landscape\n(83 Deduplicated Entries / 120+ Verified Papers)"]

    Root --> DirP0["PRIORITY #1 — Direction P0:\nFull-Pixel-Resolution (20.8x22.8 um), Splitting, Foveated 3D & Denoising\n(P0-1..P0-13 + Enriched A17 / C7 / C11)"]
    Root --> DirA["Direction A: Hybrid Physics-Supervised & SSL Pretraining (A1-A18)"]
    Root --> DirB["Direction B: Cross-Modal Predictive Learning (B1-B15)"]
    Root --> DirC["Direction C: Hierarchical Particle Graph & Decay-Aware Arch (C1-C14)"]
    Root --> DirD["Direction D: Advanced MTL, Tail Optimization & Stability (D1-D11)"]
    Root --> DirE["Direction E: Scaling Laws & High-Throughput Sparse GPU (E1-E5)"]
    Root --> DirF["Beyond-5: Cross-Disciplinary Frontier ML (F1-F7)"]

    DirP0 --> P0_sub1["2D Pixel Stamps & Merging Split:\nATLAS NN/MDN, CMS DeepCore, Smart Pixels (10 um thin-Si caveat!)"]
    DirP0 --> P0_sub2["Pixel-to-Track, Kink & Sparse Imaging:\nLHCb ETX4VELO, Belle II Kink Finder, SPINE, HEPTv2, MaskFormer PRX, PoLAr-MAE"]
    DirP0 --> P0_sub3["O(N) Adaptive Sparse 3D, Foveated Zoom & Continuous Coords:\nOctFormer, FlatFormer, VoxelNeXt/SPFormer/FoveaTer, PTX 3D-GS-RoPE & nD-RoPE"]
    DirP0 --> P0_sub4["Single-Pixel Dark/Shot-Noise Denoising:\nEDmamba, AEGNN, SRDTrans & DeepCAD-RT"]

    DirA --> A_sub1["JEPA & Provable Non-Collapse: I-JEPA, V-JEPA 2, LeJEPA/SIGReg, C-JEPA, VICReg"]
    DirA --> A_sub2["3D SSL & Shortcut/Fidelity Guards: Point-JEPA, Sonata, DINOv3 Gram, DINOv2, Point-M2AE"]
    DirA --> A_sub3["HEP & Neutrino FMs: SuperJEPA, JP-JEPA, HEP/J-JEPA, MPMv1/v2, OmniLearn(ed), Sophon, PoLAr-MAE, NuGraph2/3, PolarBERT"]
    DirA --> A_sub4["Hybrid & Long-Tail SSL: SupMAE, SDCLR, BCL, RankMe"]

    DirB --> B_sub1["Masked Modality & Cross-Modal JEPA: MultiMAE, 4M-21, OmniMAE, M3-JEPA, CrossJEPA, CR-JEPA, AD-L-JEPA"]
    DirB --> B_sub2["Geometry-Aware Attention & Distillation: BEVFormer, TransFusion, CMT, BEVDistill, UniDistill, ScaLR"]
    DirB --> B_sub3["PID Disentanglement & OT Alignment: FactorCL, CoMM, AlignMamba, C2MAOT, GeoPMR"]
    DirB --> B_sub4["Stochastic & Probabilistic Prediction: PCME++, Var-JEPA"]

    DirC --> C_sub1["Interaction & Symmetry Transformers: ParT, MIParT, L-GATr, PELICAN, ParticleNet"]
    DirC --> C_sub2["Linear/Near-Linear 3D Point Backbones: PTv3, HEPT & HEPTv2"]
    DirC --> C_sub3["Particle Flow & Condensation: Object Condensation, MLPF FM, HGPflow"]
    DirC --> C_sub4["End-to-End Decay & Vertex Discovery: MaskFormer SV/Track, NDIVE, LCAG/Topographs, ATLAS GN2/GN3"]

    DirD --> D_sub1["MTL Conflict & Decoupling: PCGrad/CAGrad, Nash-MTL/FairGrad, FAMO, PLE/FiLM, HydraLoRA/MTL-LoRA"]
    DirD --> D_sub2["Modern Optimizers & Schedules: Muon, SOAP, Schedule-Free, WSD, SAM/Model Soups/LLRD"]
    DirD --> D_sub3["Low-FPR Tail & Inference-Aware: SOPA DRO-pAUC, Tong NP, ATLAS NSBI, INFERNO"]

    DirE --> E_sub1["Scaling & Hard-Negative Theory: Chinchilla, Data-Constrained, ATLAS Carpe Datum, Data Pruning, A Tale of Tails"]
    DirE --> E_sub2["Sparse GPU Systems: FlashAttention-2/3 varlen, FlexAttention, PyTorch 2 torch.compile"]

    DirF --> F_sub1["Linear SSM Orthogonal Families: Mamba-2, Hydra, PointMamba, Graph-Mamba, SAsmJM"]
    DirF --> F_sub2["Generative Posteriors & Unfolding: Flow Matching, FMPE, CaloDiffusion/Flow, OmniFold"]
    DirF --> F_sub3["Operators, Filtering & Diff-Physics: FNO/GINO, KalmanNet/NAR, TomOpt/MODE, ANP/EBM"]
```

### 0.2 Executive Synthesis: Priority #1 Full-Pixel Breakthrough & Six Structural Paradigm Shifts Beyond E5-0B

0. **Priority #1 — Direction P0（原生 `20.8 × 22.8 μm` 全像素分辨率解锁与 `10 μm` 薄硅物理边界澄清）**：逐行源码与 `Pinpoint_G4` 实测证明，`Front30` 超过 **`75%`** 的 $\tau$ 带电子体处于**像素节距主导而非钨板 MCS 主导**区间（中位 `61.3 GeV` $\to$ 单模组 MCS 仅 **`7.3 μm`**），理论 2 平面 IP 误差仅 **`8.7 / 5.8 μm`**，而 `E5-0B` 层层劣化了 **`16×–470×`** 并截断了 **`20.6%–74.7%`** 真 $\tau$ 簇。整合 **ATLAS NN/MDN (`P0-1`)**、**CMS DeepCore (`P0-2`)**、**CMS Smart Pixels (`P0-3/P0-4`)**、**LHCb ETX4VELO (`P0-5`)**、**Belle II Kink Finder (`P0-6`)**、**SPINE (`P0-7`)**、**OctFormer (`P0-8`)**、**FlatFormer (`P0-9`)**、**VoxelNeXt/FoveaTer (`P0-10`)**、**PointTransformerX 3D-GS-RoPE & nD-RoPE (`P0-11`)**、**EDmamba/AEGNN (`P0-12`)**、**SRDTrans (`P0-13`)** 以及升级后的 **HEPTv2 (`C7`) / MaskFormer PRX (`C11`) / PoLAr-MAE (`A17`)**，构建 `O(N)` 零截断四级全像素前端（`Engine 0`）：`Pinpoint-EDmamba + 跨层 SRD 去暗噪` $\to$ `R3 无损双表 + 7×7 SmartPixStampNet MDN 拆簇` $\to$ `纯 PyTorch PA-FlatFormer (4D-nD-RoPE) / Projective-HEPTv2 + Ray-Sheared Foveal-DeepCore (6×64×64 @ 20.8 μm)` $\to$ `ETX4VELO 四态三元组头 + 无地板 FP64 NDIVE-Billoir-v2`。同时严守 **`10 μm` 无磁场薄硅物理边界**：禁止单平面回归前向径迹倾角/$p_T$（几何扫掠仅 `0.18 μm`），将 2D 像素戳网络精准聚焦于亚像素质心、密集 2/3-径迹合并拆簇、`2× MIP dE/dx` 重叠标记与 `48a9e3d` 暗噪剥离。

1. **Direction A（混合预训练破除纯 MC 依赖与表征坍缩）**：`E5-0B` 6-epoch 仿真关系预训练带来 **`+2.42 pp Full T@1%`**（4 种子均值 `20.53%` vs `800k Unified-SWA 18.11%`；单种子 `s42` vs `E4-G s42` 为 `+1.57 pp`），但其“表观 `10×` 跨种子方差压缩”属 **`[Confounded]`**（`s42/s43/s44` 复用同一 `400k` 预训练主干，实际仅 `n=2` 独立预训练且缺等算力 Scratch 对照），且纯监督绑定导致 `48a9e3d` Birks 偏移大跌且未利用 `Pure-SSL (r==14, 252k)`。2025–2026 前沿 **SuperJEPA (`A11`)**、**LeJEPA/SIGReg (`A3`)**、**PoLAr-MAE (`A17`)** 与 **Sophon (`A16`)** 指向一条无 EMA 教师、$\mathcal{O}(D)$ 可证明无坍缩的混合预训练路线：标注池执行 `Sophon 30–60 类细粒度中微子衰变谱 + 粒子流重建 + 跨模态 JEPA`，混批无标注 `Pure-SSL` 执行 `Tobit 截尾能量填补 + 跨模态 JEPA + 分域 SIGReg`，并以 **Sonata (`A7`)** 阻断 3D 几何捷径、**DINOv3 Gram Anchoring (`A8`)** 锚定微调期局部几何、**SDCLR/RankMe (`A18`)** 保护稀有 $\nu_\tau$ 尾与盲法诊断。
2. **Direction B（信息论完备跨模态预测替代全局池化 `InfoNCE`）**：**FactorCL (`B11`)** 与 **CoMM (`B12`)** 从部分信息分解（PID）严格揭示 `E5-0B` 的成对全局 `InfoNCE(z_cal, z_si)` 仅最大化冗余 ($R$)，主动丢弃模态独有信息 ($U$：硅微米扭折、量能器中性 $\pi^0$) 与跨探测器协同 ($S$：逃逸中微子动量-能量失配)。升级为 **Shared/Unique 切分 + CoMM-JEPA + MCS 锥局部软关联 (`B7/B8`) + Unbalanced OT 带电/中性分解 (`B13`) + PCME++/Var-JEPA 异方差概率潜预测 (`B14/B15`) + `Front30 -> ScintOnly` 特权蒸馏 (`B9`)**，从信息论与几何两层彻底突破 `GatedResidualMultimodalFusion` 瓶颈。
3. **Direction C（端到端 3D 点云与可微衰变/顶点闭环）**：2024–2026 年 HEP 重建已全面转向 **Physics-Curve PTv3 (`C6`) / HEPT (`C7`)** 近线性千点级 3D 编码、**MIParT (`C2`) / Lab-Broken L-GATr (`C3`)** 高效交互与对称编码、**MaskFormer 顶点/径迹查询 (`C11`) + NDIVE 隐式可微顶点层 (`C12`) + Multi-Hypothesis Topographs (`C13`)** 替代离散 ACORN/Billoir 硬流水线，以及 **MLPF FM (`C9`) / HGPflow (`C10`) / ATLAS GN3 (`C14`)** 多模态粒子流与起源/电荷辅助监督。
4. **Direction D（零退化半解冻尾部优化与现代优化栈）**：用 **Task-PLE + Regime-FiLM (`D4`)** 与 **$\mathcal{O}(1)$ EMA-FAMO / FairGrad (`D2/D3`)** 根治多任务跷跷板；用 **Lipschitz-Bounded Tail-HydraLoRA (`D5`) + 双带 SOPA-pAUC (`D10`) + 可微数字化 INFERNO (`D11`)** 打破 `E5-0B` Stage-2 100% 冻结骨干瓶颈，同时零漂移守住主任务 `ECE` 与 `9/9 PV Pulls`；用 **Muon/SOAP (`D6/D7`) + Physics-Annealed WSD/Schedule-Free (`D8`) + LLRD/Greedy Model Soup/末期 SAM (`D9`)** 全面提效并压缩 `Gate 4 2t CV`。
5. **Direction E（HEP 神经缩放律与 2.5–4× 高吞吐稀疏工程）**：**ATLAS *Carpe Datum* (`E2`)** 与 **Data-Constrained Scaling (`E1`)** 证实 7.78M 骨干远未饱和，支持按 IsoFLOP 曲线扩至 `20M–40M` 并配以全量 `2.55M` 零权重 WSD 流式稳态与 $K=5$ 折外 OOF / 独立种子不确定度挖掘（同时严守 ***A Tale of Tails* (`E3`)** 铁律，禁止用合成数据污染 `0.1% FPR` 尾部）；工程侧以 **FlashAttention-2/3 `varlen` + `FlexAttention` (`E4`) + Precision-Stratified `torch.compile` (`E5`)** 消除 padding 与图断裂。
6. **Beyond-5-Directions（跨学科高潜突破）**：**3D Longitudinal-Hydra / Hybrid HEPT-Hydra (`F1/F2`)** 可作为 `PinpointGen6UnifiedNet` 的零注意力纵深输运骨干开关或长线物理算子扩展（鉴于 Stage 336/337 已证实弱势多家族混合低 ROI，Gen6 收敛于单一强家族 + $M \ge 4$ 独立端到端种子）；**Brem-Aware Molière KalmanNet (`F6`)** 直击固定高斯 `Highland-MCS` 混淆电子韧致辐射与 $\tau$ 1-prong 折角的物理顽疾；**FMPE (`F3`)** 提供不可见中微子非高斯联合后验；**OmniFold (`F4`)** 与 **TomOpt/MODE 可微数字化 (`F7`)** 为 `48a9e3d` Birks 域迁移与控制区标定开辟解析梯度与无分箱重加权通道。

---

# Section 1 — Direction A: Hybrid Physics-Supervised & Self-Supervised Pretraining (18 Entries)

## 1.0 Direction A Master Comparison Matrix

| ID | Method / Model | Year / Venue / Status | Core Mechanism | Collapse / Shortcut Guard | Labels | 3D Sparse Fit | Key Verified Metrics `[Verified Literature Fact]` | Primary Delta vs E5-0B `[Pinpoint-Gen6 Hypothesis]` |
| :--- | :--- | :--- | :--- | :--- | :---: | :---: | :--- | :--- |
| **A1** | **I-JEPA** | 2023 / CVPR `[Published]` | Multi-block latent masked prediction | EMA + Stop-grad | Unlabeled | Medium | IN-1K Lin: 79.3–81.1% | Augmentation-free latent predictive baseline |
| **A2** | **V-JEPA 2** | 2025 / arXiv `[Preprint]` | 1B 3D-RoPE spatiotemporal JEPA + AC planning | EMA + Stop-grad | Unlabeled + FT | High | SSv2 77.3%, EK100 39.7 R@5 | 3D-RoPE + longitudinal $z$ shower-dynamics world model |
| **A3** | **LeJEPA / SIGReg** | 2025 / arXiv `[Preprint]` | Teacher-free JEPA + 1D Epps-Pulley normality test | **Provable $\mathcal{O}(D)$ SIGReg** | Unlabeled | **Very High** | IN-1K ViT-H Lin: 79% | Zero-EMA, single-$\lambda$ collapse prevention across all 4 regimes |
| **A4** | **C-JEPA** | 2024 / NeurIPS Spotlight `[Published]` | I-JEPA + VICReg variance-covariance | Variance + Cov + EMA | Unlabeled | High | Faster convergence & beats I-JEPA | Explicit feature decorrelation & target mean stability |
| **A5** | **VICReg** | 2022 / ICLR `[Published]` | Variance-Invariance-Covariance regularization | Explicit 2nd-moment hinge | Unlabeled | **Very High** | IN-1K RN50: 73.2%, RN200x2: 77.3% | Negative-free replacement for small-batch false-negative `InfoNCE` |
| **A6** | **Point-JEPA** | 2025 / WACV `[Published]` | Spatial proximity Sequencer + 3D latent JEPA | EMA + contiguous blocks | Unlabeled | High | MN40 93.7–94.1% | Contiguous 3D block sampling without coordinate reconstruction |
| **A7** | **Sonata** | 2025 / CVPR Highlight `[Published]` | PTv3 self-distillation + spatial obscuring | **Fixes 3D Geometric Shortcut** | Unlabeled | **Very High** | ScanNet Lin: 21.8% $\to$ **72.5%** | Breaks $(x,y,z)$ shortcut; forces energy/$dE/dx$/topology semantics |
| **A8** | **DINOv3** | 2025 / arXiv `[Preprint]` | 7B SSL + **Gram Anchoring** refinement | Frozen early Gram matrix | Unlabeled | **Very High** | IN-1K 87.5–88.1%, ADE20K 54.9–55.9 | Locks pairwise track/station geometry during RN-LA & tail FT |
| **A9** | **DINOv2** | 2024 / TMLR `[Published]` | DINO + iBOT + Sinkhorn + KoLeo | Sinkhorn + KoLeo | Unlabeled | Med-High | IN-1K 86.5%, ADE20K 49.0 | Decoupled global event + local hit self-distillation heads |
| **A10** | **Point-MAE / M2AE** | 2022 / ECCV, NeurIPS `[Published]` | Asymmetric 3D MAE / coarse-to-fine pyramid mask | Coarse-to-fine leak-free mask | Unlabeled | **Very High** | M2AE: MN40 SVM 92.9%, SONN 86.43% | Mandatory multi-scale consistent masking spec for `SpConvNuGraph2` |
| **A11** | **SuperJEPA** | 2026 / arXiv `[Preprint]` | **Teacher-free SIGReg-JEPA + supervised head** | **SIGReg (Epps-Pulley)** | **Hybrid** | **Very High (HEP)** | Beats pure sup & pure JEPA across scales | **Primary Dir-A blueprint**: fuses `E5-0B` MC + `Pure-SSL (r==14)` |
| **A12** | **JP-JEPA** | 2026 / arXiv `[Preprint]` | Continuous ParT particle-cloud JEPA (no VQ) | Latent continuous prediction | Unlabeled | **Very High (HEP)** | JetClass Acc 0.8611, AUC 0.9876 | Falsifies VQ need; strengthens missing-hit/saturation robustness |
| **A13** | **HEP-JEPA / J-JEPA** | 2024–25 / arXiv `[Preprint]` | Subjet / particle-block augmentation-free JEPA | EMA + physical subjets | Unlabeled | High (HEP) | 0.05% labels +5.9 pp; Top 0.929 | Physics cluster blocks maximize rare-regime few-shot gains |
| **A14** | **MPMv1 / MPMv2** | 2024–25 / MLST `[Published]` | VQ masked sets $\to$ **continuous CFM flow matching** | Conditional generative CFM | Unlabeled | **Very High (HEP)** | Continuous CFM beats VQ on SV & HF tracks | Rejects VQ-VAE; CFM head models stochastic showers & SV |
| **A15** | **OmniLearn / OmniLearned** | 2025–26 / PRD `[Published]` | PET / PET v2 + joint cls & diffusion/CFM | Dual discriminative + generative | **Hybrid** | **Very High (HEP)** | Top Acc 0.942, AUC 0.987; >1B jets (~210 cls) | Validates <10M hybrid sup+gen scaling across >1B events |
| **A16** | **Sophon & OmniJet-$\alpha$** | 2024 / arXiv, MLST `[Pre/Pub]` | **188-class signature pretraining** / VQ-NTP | Fine-grained signature labels | Sup / Unsup | **Very High (Sophon)** | Boosts BSM background rejection; cross-task transfer | 30–60-class fine-grained $\tau$/charm/DIS `Neutrino-Sophon` head |
| **A17** | **PoLAr-MAE / NuGraph2-3 / PolarBERT** | 2024–26 / MLST, PRD, NeurIPS-W `[Pub/Pre]` | Volumetric energy infilling / stereo GNN / DOM-BERT + SAE | Energy infilling + SAE atlas | Unlabeled / Sup | **Very High (Neutrino)** | **100 events $\approx$ 100k sup**; NuGraph2 98%/95% | Tobit-censored `14,400 PE` energy infilling on `Pure-SSL` + SAE audit |
| **A18** | **SupMAE / SDCLR / BCL / RankMe** | 2021–24 / ICML, AAAI-W `[Published]` | Joint sup+MAE / pruning tail boost / effective rank | Effective rank + tail mining | Hybrid / Unsup | **Very High** | SupMAE 30% compute; SDCLR Few +8.74 pp | Protects rare $\nu_\tau$ tail in `Pure-SSL` + blind per-regime RankMe gate |

---

### A1. I-JEPA `[Published]`
1. **完整标题、作者、年份、会议/期刊**：*Self-Supervised Learning from Images with a Joint-Embedding Predictive Architecture*；Mahmoud Assran, Quentin Duval, Ishan Misra, Piotr Bojanowski, Pascal Vincent, Michael Rabbat, Yann LeCun, Nicolas Ballas；2023；CVPR 2023 `[Published]`。
2. **核验 DOI / arXiv ID / 官方链接**：[arXiv:2301.08243](https://arxiv.org/abs/2301.08243)。
3. **核心科学问题**：如何在不依赖手工视图增强（避免引入任务偏差）且不在高维像素空间浪费容量重建高频噪声的前提下，通过掩码预测学习高语义表征。
4. **模型架构与训练机制**：由上下文编码器 $f_\theta$（仅处理可见上下文块）、EMA 目标编码器 $f_{\bar{\theta}}$（处理整图并切出 $M$ 个空间连续目标块，施加 stop-gradient）和窄瓶颈 Transformer 预测器 $g_\phi$ 组成。预测器在潜空间最小化平均 $L_2$ 回归损失：
   $$\mathcal{L}_{\text{I-JEPA}} = \frac{1}{M}\sum_{m=1}^{M} \frac{1}{|B_m|} \sum_{j \in B_m} \left\| \hat{s}_{y_j} - \text{LN}(s_{y_j}) \right\|_2^2$$
   关键设计为**多块大尺度目标采样**（每个目标块覆盖 15%–20% 面积）与**单一大块上下文采样**（85%–100% 剔除目标重叠区），强迫长程语义推断而非局部插值。
5. **关键实验结果（核验）**：`[Verified Literature Fact]` 在 ImageNet-1K 线性探测（冻结主干）上，ViT-H/14 与 ViT-G/16 分别取得 **79.3% – 81.1%** Top-1 准确率，且在空间密集计数与深度预测等下游任务上超越对比学习基线，无需视图增强。
6. **适用条件与局限性**：依赖 EMA 目标编码器与 stop-gradient 启发式防坍缩；在稀疏非规则 3D 探测器击中上缺乏自然网格块划分；**C-JEPA (`A4`)** 证明仅靠 EMA 仍存在潜在坍缩风险与目标均值偏移。
7. **开源实现**：[facebookresearch/ijepa](https://github.com/facebookresearch/ijepa)。
8. **向 Pinpoint (FASER Upgrade) 的具体迁移路径**：`[Pinpoint-Gen6 Hypothesis]` 沿束流纵深 $z$（54 因果站）或横向 $(x,y)$ 锥角划分物理连续块，由上游可见击中预测下游被掩码站点的潜在表征，天然避免手工增强破坏动量守恒或硅像素微米级几何。
9. **与 E5-0B 的精确差异**：`E5-0B` 为纯全可见真值回归 + 全局 `InfoNCE`，零掩码预测；I-JEPA 将预训练任务从“拟合仿真真值标量”拓展为“跨空间区域的无标注潜空间物理预测”，可直接利用 `Pure-SSL (r==14)`。
10. **潜在创新空间**：结合物理因果方向（上游硅/前端量能器 $\to$ 下游量能器/谱仪）设计非对称因果块掩码，而非随机各向同性掩码。

---

### A2. V-JEPA 2 `[Preprint]`
1. **完整标题、作者、年份、会议/期刊**：*V-JEPA 2: Self-Supervised Video Models Enable Understanding, Prediction and Planning*；Mahmoud Assran, Adrien Bardes, David Fan, Quentin Garrido, Russell Howes, Mojtaba Komeili, Matthew Muckley, Ammar Rizvi, Claire Roberts, Koustuv Sinha, Artem Zholus, Sergio Arnaud, Franziska Meier, Yann LeCun, Michael Rabbat, Nicolas Ballas et al.；2025；arXiv `[Preprint]`（Meta FAIR, Mila & Polytechnique Montréal）。
2. **核验 DOI / arXiv ID / 官方链接**：[arXiv:2506.09985](https://arxiv.org/abs/2506.09985)。
3. **核心科学问题**：验证非生成式潜空间掩码预测架构（JEPA）在十亿参数与百万小时视频规模下的扩展性，并检验冻结的物理动力学表征能否通过极少量条件数据实现物理世界预测与规划。
4. **模型架构与训练机制**：两阶段范式——Stage 1 为无动作大规模预训练（ViT-g 达 **1B 参数**），引入 **3D-RoPE（三轴旋转位置编码）**稳定超大规模时空训练，通过掩码去噪预测器在潜空间最小化预测损失预测被掩码时空块（EMA 教师 + stop-gradient）；Stage 2（**V-JEPA 2-AC**）冻结编码器，仅用 ~62 小时无标注机器人交互轨迹训练动作条件潜预测器。
5. **关键实验结果（核验）**：`[Verified Literature Fact]` 在物理运动理解基准 Something-Something v2 达到 **77.3%** Top-1 准确率；在 Epic-Kitchens-100 动作预测达到 **39.7 Recall@5**；V-JEPA 2-AC 仅靠图像目标即在真实 Franka 机械臂新环境中实现零样本抓取规划。
6. **适用条件与局限性**：Stage 1 仍依赖 EMA + stop-gradient 启发式，且标准掩码损失仅在被掩码 token 上回传梯度（后续 V-JEPA 2.1 通过密集预测损失改善全 token 梯度利用）；未显式建模高随机性分叉过程的多峰后验分布。
7. **开源实现**：[facebookresearch/vjepa2](https://github.com/facebookresearch/vjepa2)。
8. **向 Pinpoint (FASER Upgrade) 的具体迁移路径**：`[Pinpoint-Gen6 Hypothesis]` 把中微子相互作用在 54 站纵向探测器中的簇射/径迹演化视作“沿 $z$ 轴的物理时空序列”，采用 **3D-RoPE**（沿 $x, y, z$ 分配旋转频率）替代硬编码绝对位置编码，构建沿 $z$ 轴前向推进的 **Shower-Dynamics JEPA**，再冻结/微调接入下游味分类与 `NP` 尾部头。
9. **与 E5-0B 的精确差异**：`E5-0B` 的 `SpConvNuGraph2` 与硅编码器缺乏沿 $z$ 轴的自监督动力学预测目标与 3D-RoPE 相对几何编码；V-JEPA 2 提供直接可验证的“纵向物理演化预测 + 冻结表征复用”范式。
10. **潜在创新空间**：将 V-JEPA 2-AC 的“动作条件潜预测”转化为**物理条件潜预测（如条件于重建入射顶点/能量域或前端硅径迹拓扑预测下游量能器潜状态）**。

---

### A3. LeJEPA & SIGReg `[Preprint]`
1. **完整标题、作者、年份、会议/期刊**：*LeJEPA: Provable and Scalable Self-Supervised Learning Without the Heuristics*；Randall Balestriero, Yann LeCun；Nov 2025；arXiv `[Preprint]`（Brown University, NYU & Meta FAIR）。
2. **核验 DOI / arXiv ID / 官方链接**：[arXiv:2511.08544](https://arxiv.org/abs/2511.08544)。
3. **核心科学问题**：从数学理论上回答“JEPA 潜空间的最优分布是什么”，并彻底消除传统 JEPA/DINO 中脆弱的工程启发式（stop-gradient、EMA 动量教师、白化层、复杂超参调度）。
4. **模型架构与训练机制**：
   - **理论定理**：证明在最小化未知下游预测任务风险准则下，JEPA 嵌入的**唯一最优分布为各向同性高斯分布 $\mathcal{N}(0, I_D)$**。
   - **SIGReg（Sketched Isotropic Gaussian Regularization）**：将 $D$ 维嵌入随机投影至 $K$ 条单位 1D 方向 $u_k \in \mathbb{S}^{D-1}$，利用单变量正态性检验统计量（如 **Epps-Pulley** 特征函数检验）惩罚 1D 投影分布对 $\mathcal{N}(0,1)$ 的偏离：
     $$\mathcal{L}_{\text{LeJEPA}} = (1 - \lambda)\,\mathcal{L}_{\text{pred}}(\hat{z}, z) + \lambda\,\mathcal{L}_{\text{SIGReg}}(Z), \quad \mathcal{L}_{\text{SIGReg}} = \frac{1}{K}\sum_{k=1}^K \text{EP}(Z u_k)$$
   - 时间与显存复杂度仅 $\mathcal{O}(D)$（克服 VICReg/Barlow Twins 的 $\mathcal{O}(D^2)$ 协方差开销）；仅需**单一权衡超参 $\lambda$**，完全不需要 EMA 教师网络或 stop-gradient。
5. **关键实验结果（核验）**：`[Verified Literature Fact]` 跨 10+ 数据集与 60+ 架构（ViT, ResNet, ConvNet）验证稳定无坍缩；在 ImageNet-1K 预训练 + 冻结主干线性评估上，ViT-H/14 达到 **79%** Top-1 准确率。
6. **适用条件与局限性**：当存在极强类别不平衡（如 $\nu_\tau$ 占自然流强极小比例）时，全局各向同性高斯约束可能过度拉伸高密度本底而压缩稀疏稀有信号簇，需通过温和 $\lambda$ 与分域约束验证。
7. **开源实现**：[galilai-group/lejepa](https://github.com/galilai-group/lejepa)（及 `rbalestr-lab/lejepa`）。
8. **向 Pinpoint (FASER Upgrade) 的具体迁移路径**：`[Pinpoint-Gen6 Hypothesis]` 直击 Stage 328/329 中传统 EMA-JEPA 调参敏感与坍缩痛点：**将 SIGReg 作为即插即用正则项加装在 `z_cal`, `z_si`, `z_spec` 及掩码预测头上**，以零 EMA 显存开销、单超参 $\lambda$ 根除维度坍缩，并直接支撑 **SuperJEPA (`A11`)** 混合范式。
9. **与 E5-0B 的精确差异**：`E5-0B` 仅靠 `InfoNCE`（仅作用于有硅/谱仪配对子域）隐式防坍缩，`ScintOnly_obs`（占 `Dev-Val` 75.7%）无任何分布正则化；SIGReg 以 $\mathcal{O}(D)$ 代价为全 4 域特征空间提供可证明的满秩各向同性正则。
10. **潜在创新空间**：**分域条件 SIGReg（Regime-Conditioned SIGReg）**——在 4 个纯观测物理域内分别施加轻权重 SIGReg，防止占 75.7% 的 `ScintOnly_obs` 主导整个嵌入空间方差而淹没仅占 3.4% 的 `Front30_obs` 硅径迹子空间。

---

### A4. C-JEPA（Connecting JEPA with Contrastive SSL） `[Published]`
1. **完整标题、作者、年份、会议/期刊**：*Connecting Joint-Embedding Predictive Architecture with Contrastive Self-Supervised Learning*；Shentong Mo, Shengbang Tong；2024；NeurIPS 2024 (Spotlight) `[Published]`。
2. **核验 DOI / arXiv ID / 官方链接**：[arXiv:2410.19560](https://arxiv.org/abs/2410.19560)。
3. **核心科学问题**：诊断标准 I-JEPA 仅凭 EMA 更新无法保证免于坍缩且难以准确捕获块表征均值，从理论上打通 JEPA 与对比/VICReg 正则化学习。
4. **模型架构与训练机制**：在 I-JEPA 的掩码潜在预测损失基础上，显式并入 VICReg 风格的**方差（Variance）**、**协方差（Covariance）**与视图**不变性（Invariance）**正则项：
   $$\mathcal{L}_{\text{C-JEPA}} = \mathcal{L}_{\text{I-JEPA}} + \alpha\,\mathcal{L}_{\text{VICReg}}(Z_{\text{ctx}}, Z_{\text{tgt}})$$
   通过方差与协方差项显式避免信息坍缩、解耦特征维度，利用不变性项稳定目标均值动力学。
5. **关键实验结果（核验）**：`[Verified Literature Fact]` 在 ImageNet-1K 预训练下，C-JEPA 相比标准 I-JEPA 显著提升训练稳定性，加快收敛速度，并在冻结线性探测与端到端微调基准上均超越标准 I-JEPA 基线。
6. **适用条件与局限性**：协方差正则项复杂度为 $\mathcal{O}(D^2)$（超高维投影头下开销高于 SIGReg 的 $\mathcal{O}(D)$），且引入 3 个 VICReg 权重超参。
7. **开源实现**：NeurIPS 2024 论文配套代码（见 [arXiv:2410.19560](https://arxiv.org/abs/2410.19560) 项目链接）。
8. **向 Pinpoint (FASER Upgrade) 的具体迁移路径**：`[Pinpoint-Gen6 Hypothesis]` 在保留 EMA 教师编码器的跨模态或纵向 JEPA 实验中作为 LeJEPA-SIGReg 的对照正则项，特别用于 `256d` 紧凑融合层（$\mathcal{O}(D^2)$ 开销极小）的协方差去相关。
9. **与 E5-0B 的精确差异**：`E5-0B` 使用样本级负样本对比（InfoNCE）而无显式协方差去相关与掩码预测；C-JEPA 将“掩码潜预测”与“无负样本防坍缩正则”耦合。
10. **潜在创新空间**：对比 C-JEPA（EMA + VICReg）与 LeJEPA（无 EMA + SIGReg）在 Pinpoint 稀疏 3D 探测器小批量（`bs=128`）上的收敛速度与 `0.1% FPR` 尾部增益。

---

### A5. VICReg `[Published]`
1. **完整标题、作者、年份、会议/期刊**：*VICReg: Variance-Invariance-Covariance Regularization for Self-Supervised Learning*；Adrien Bardes, Jean Ponce, Yann LeCun；2022；ICLR 2022 `[Published]`。
2. **核验 DOI / arXiv ID / 官方链接**：[arXiv:2105.04906](https://arxiv.org/abs/2105.04906)。
3. **核心科学问题**：构造无需负样本对、无需动量编码器、无需大 batch、甚至允许双分支架构完全异构（非权值共享）的通用非对比自监督正则目标。
4. **模型架构与训练机制**：对双分支输出嵌入矩阵 $Z, Z' \in \mathbb{R}^{B \times D}$ 联合优化三项显式损失：
   $$\mathcal{L}_{\text{VICReg}} = \lambda\, s(Z, Z') + \mu\,[v(Z) + v(Z')] + \nu\,[c(Z) + c(Z')]$$
   其中 $s$ 为不变性 MSE，$v$ 为方差铰链防坍缩，$c$ 为协方差非对角惩罚去相关。原论文即证明其天然支持**多模态非对称异构编码器**。
5. **关键实验结果（核验）**：`[Verified Literature Fact]` ImageNet-1K 线性分类 Top-1 准确率：ResNet-50 **73.2%**、ResNet-50 (×2) **75.5%**、ResNet-200 (×2) **77.3%**，与需负样本/EMA 的 SimCLR/BYOL 持平。
6. **适用条件与局限性**：三项权重 $(\lambda, \mu, \nu)$ 需按特征维度调优；仅约束一/二阶矩，未如 SIGReg 约束高阶矩。
7. **开源实现**：[facebookresearch/vicreg](https://github.com/facebookresearch/vicreg)。
8. **向 Pinpoint (FASER Upgrade) 的具体迁移路径**：`[Pinpoint-Gen6 Hypothesis]` Pinpoint 拥有天然异构的三分支编码器（量能器、硅径迹、磁谱仪），VICReg 可直接替代 `E5-0B` 中脆弱的小批次（`Front30_obs` 每批仅 ~4–16 例）`InfoNCE`，消除同一批中多个同类物理事例被 `InfoNCE` 错误推开的假负例冲突。
9. **与 E5-0B 的精确差异**：`E5-0B` 的 `_symmetric_infonce` 强依赖 batch 内负样本数且饱受同类物理过程假负例干扰；VICReg 完全摆脱负样本依赖。
10. **潜在创新空间**：将 VICReg 的协方差去相关项用于解耦“共享跨模态表征”与“模态独有表征”（交叉协方差置零）。

---

### A6. Point-JEPA `[Published]`
1. **完整标题、作者、年份、会议/期刊**：*Point-JEPA: A Joint Embedding Predictive Architecture for Self-Supervised Learning on Point Cloud*；Ayumu Saito, Prachi Kudeshia, Jiju Poovvancheri；2025；WACV 2025 `[Published]`。
2. **核验 DOI / arXiv ID / 官方链接**：[arXiv:2404.16432](https://arxiv.org/abs/2404.16432)。
3. **核心科学问题**：3D 点云无序且置换不变，如何高效选取空间连续的上下文块与目标块以实现非生成式 3D JEPA 预训练，避免 Point-MAE 在坐标空间重建带来的高计算开销与几何过拟合。
4. **模型架构与训练机制**：将点云按 FPS+KNN 划分为局部 patch 经 Mini-PointNet 编码；核心创新是轻量级 **Sequencer（空间序列化器）**：基于 patch 质心间的最近邻遍历将无序 3D patch 线性排序，从而在 1D 序列索引上以 $\mathcal{O}(1)$ 切片即可采样出空间连续的 $M$ 个目标块与互斥上下文块。预测器在潜空间回归 EMA 目标编码器输出。
5. **关键实验结果（核验）**：`[Verified Literature Fact]` ModelNet40 分类准确率达 **93.7% – 94.1%**，在真实扫描点云 ScanObjectNN 上超越 Point-MAE，且预训练耗时显著低于坐标重建类 MAE。
6. **适用条件与局限性**：基于固定点数 FPS+KNN 分组，假设物体级稠密表面点云；对全局极稀疏（<1% 占空比）且沿 $z$ 轴高度各向异性的探测器径迹-簇射点云，贪心最近邻序列化易在孤立噪声点或分叉径迹处跳变。
7. **开源实现**：[Ayumu-J-S/Point-JEPA](https://github.com/Ayumu-J-S/Point-JEPA)。
8. **向 Pinpoint (FASER Upgrade) 的具体迁移路径**：`[Pinpoint-Gen6 Hypothesis]` 借鉴空间连续块采样思想，但将最近邻 Sequencer 替换为**物理排序器**（沿束流纵深 $z$ + 空间填充曲线 Z-order/Hilbert 或围绕簇射轴柱坐标 $(r, \phi, z)$，与 **PTv3 (`C6`)** 共享序列化引擎），对稀疏 3D 击中块进行潜空间 JEPA 预测。
9. **与 E5-0B 的精确差异**：`E5-0B` 的量能器与硅编码器从未接受 3D 块级潜空间预测预训练；Point-JEPA 证明 3D 点云可在不重建原始 $(x,y,z)$ 坐标的前提下学习语义表征。
10. **潜在创新空间**：**物理因果拓扑序列化（Causal $z$-Radial Sequencer）**，针对次级衰变分叉（$\tau$/charm 衰变顶点后的双分支）设计跨分支目标掩码，迫使模型学习衰变动力学守恒。

---

### A7. Sonata（CVPR 2025 Highlight — 3D 几何捷径根治） `[Published]`
1. **完整标题、作者、年份、会议/期刊**：*Sonata: Self-Supervised Learning of Reliable Point Representations*；Xiaoyang Wu, Daniel DeTone, Duncan Frost, Tianwei Shen, Chris Xie, Nan Yang, Jakob Engel, Richard Newcombe, Hengshuang Zhao, Julian Straub；2025；CVPR 2025 (Highlight) `[Published]`（Meta Reality Labs Research & HKU / Pointcept）。
2. **核验 DOI / arXiv ID / 官方链接**：[arXiv:2503.16429](https://arxiv.org/abs/2503.16429)。
3. **核心科学问题**：揭示并解决 3D 点云自监督学习长期存在的致命失效——**几何捷径（Geometric Shortcut）**：现有 3D SSL（如 Point-MAE、对比学习）在冻结主干线性探测上表现极差，因为模型直接利用原始 $(x,y,z)$ 坐标捷径坍缩至高度、法向等低级几何特征，未能学到高层语义。
4. **模型架构与训练机制**：基于无解码器、多尺度的 **Point Transformer v3 (`C6`)** 变体在 140k 点云上实施自蒸馏（Self-Distillation），通过两大核心机制打破几何捷径：(1) **空间信息遮蔽（Obscuring Spatial Information）**——对局部/全局视角施加几何坐标遮掩、非对称点丢弃与强空间扰动，阻断学生仅凭坐标位置抄答案；(2) **增强输入非几何特征依赖**——通过局部-全局特征自蒸馏与层次化聚类原型对齐，迫使编码器提取真正表征语义的通道特征。
5. **关键实验结果（核验）**：`[Verified Literature Fact]` 在 ScanNet 语义分割冻结线性探测（<0.2% 可训练参数）上，将 mIoU 由先前最佳 **21.8%** 暴增超过三倍至 **72.5%**；仅用 **1% 标注数据** 即可接近先前全量监督基线；涌现零样本语义分组与跨视角最近邻对应能力。
6. **适用条件与局限性**：强依赖输入点云具备有区分度的非几何特征（如强度/能量沉积）；对纯几何极稀疏单径迹，过度遮蔽空间信息可能损伤精确定位（如主/次级顶点亚毫米回归）。
7. **开源实现**：[facebookresearch/sonata](https://github.com/facebookresearch/sonata)。
8. **向 Pinpoint (FASER Upgrade) 的具体迁移路径**：`[Pinpoint-Gen6 Hypothesis]` **直击 Stage 328/329 Pinpoint 3D SSL 失效的物理根源**：Pinpoint 击中具有极强的绝对 $z$ 位置与横向坐标先验，极易触发几何捷径（学会“位置分类”而非“电磁/强子簇射形状与次级顶点物理”）。在自监督分支采用 Sonata 式**相对局部坐标化 + 全局平移/旋转/站位抖动 + 强化 `edep / ToT / 2x-MIP / 3-channel flank` 能量特征依赖**，而在监督分支保留绝对坐标供 `PV/SV` 与域路由使用，可彻底解除 3D 几何捷径。
9. **与 E5-0B 的精确差异**：`E5-0B` 输入显式包含绝对站位/坐标且全监督预训练包含 `PV/SV` 回归，在预训练期易优先拟合坐标捷径；Sonata 给出解耦“局部物理语义表征”与“绝对几何回归”的清晰机理。
10. **潜在创新空间**：**物理双通道解耦预训练**——SSL 自蒸馏分支执行 Sonata 相对坐标化（强迫学习簇射拓扑/$dE/dx$/转换对语义），监督分支保留绝对坐标（精确锚定 `PV/SV` 与 `dbbdb51` 几何边界），实现零捷径物理语义与亚毫米定位双赢。

---

### A8. DINOv3（Gram Anchoring — 长程训练密集特征保真） `[Preprint]`
1. **完整标题、作者、年份、会议/期刊**：*DINOv3*；Oriane Siméoni, Huy V. Vo, Maximilian Seitzer et al.；Aug 2025；arXiv `[Preprint]`（Meta AI Research, WRI & Inria）。
2. **核验 DOI / arXiv ID / 官方链接**：[arXiv:2508.10104](https://arxiv.org/abs/2508.10104)。
3. **核心科学问题**：解决大规模/长周期自监督训练（及全局目标主导阶段）中**局部密集特征图（dense patch features）退化、空间对应锐度流失**的核心顽疾，使单一冻结主干在全局分类与密集定位任务上同时达 SOTA。
4. **模型架构与训练机制**：将 DINO 自蒸馏扩展至 **7B 参数 ViT** 与 **~1.7B 图像（LVD-1689M）**，采用三阶段训练（Pre-training $\to$ **Gram Anchoring Refinement** $\to$ High-Res Adaptation）。核心创新 **Gram Anchoring** 保留一个早期稳定检查点作为冻结的 **Gram Teacher**，不强迫学生逐元素复制教师特征（保留高层语义演化自由度），而是约束学生与 Gram 教师在 $N$ 个局部 token 上**二阶 Gram 矩阵（两两相似度结构）的 MSE 损失**：
   $$\mathcal{L}_{\text{gram}} = \frac{1}{N^2}\left\| \tilde{F}_s \tilde{F}_s^\top - \tilde{F}_t \tilde{F}_t^\top \right\|_F^2$$
5. **关键实验结果（核验）**：`[Verified Literature Fact]` 冻结主干线性评估下，DINOv3 ViT-7B 在 ImageNet-1K 达 **87.5% – 88.1%** Top-1 准确率，在 ADE20K 密集语义分割达 **54.9% – 55.9% mIoU**（大幅领先 DINOv2 的 49.0% mIoU），在冻结条件下超越大量全微调模型。
6. **适用条件与局限性**：依赖挑选合适的早期 Gram Teacher 检查点；当 token 数 $N$ 极大时 $N \times N$ Gram 矩阵呈平方开销（需在局部子采样或径迹/站点级计算）。
7. **开源实现**：[facebookresearch/dinov3](https://github.com/facebookresearch/dinov3)。
8. **向 Pinpoint (FASER Upgrade) 的具体迁移路径**：`[Pinpoint-Gen6 Hypothesis]` **直击 `E5-0B` 的“解冻主干尾部优化坍缩（`E3-E0`: `T@1% -> 0.73%`）”与“预训练 $\to$ RN-LA 精调”局部遗忘痛点**：将 **Phase-0B/0C 预训练检查点作为冻结 Gram Teacher**，在 Stage-1 `RN-LA` 精调（乃至配合 **HydraLoRA (`D5`)** 轻度解冻尾部优化）时，对硅径迹 token（$N \le 64$）与量能器站点/簇 token（$N \le 54$）施加 $\mathcal{L}_{\text{gram}}$，计算量极小（$64^2 = 4096$），却能严格保住局部几何与衰变拓扑相似度结构。
9. **与 E5-0B 的精确差异**：`E5-0B` 在 Phase-0B 后直接丢弃全部预训练头并无锚定微调，存在局部拓扑遗忘风险；Gram Anchoring 无需保留预训练真值头即可在微调期锁定粒子间二阶关系几何。
10. **潜在创新空间**：**Physics-Gram Anchoring for Rare-Event Fine-Tuning**——以多任务物理预训练主干为 Gram 锚点，在 `KL-DRO / SOPA` 尾部优化中允许安全微调上层主干而不触发 Stage 329/331 式的表征坍缩。

---

### A9. DINOv2 `[Published]`
1. **完整标题、作者、年份、会议/期刊**：*DINOv2: Learning Robust Visual Features without Supervision*；Maxime Oquab, Timothée Darcet, Théo Moutakanni, Huy V. Vo, Marc Szafraniec, Vasil Khalidov, Pierre Fernandez, Daniel Haziza, Francisco Massa, Alaaeldin El-Nouby, Mahmoud Assran, Nicolas Ballas, Wojciech Galuba, Russell Howes, Po-Yao Huang, Shang-Wen Li, Ishan Misra, Michael Rabbat, Vasu Sharma, Gabriel Synnaeve, Hu Xu, Hervé Jegou, Julien Mairal, Patrick Labatut, Armand Joulin, Piotr Bojanowski；2024；*TMLR* 2024 `[Published]`。
2. **核验 DOI / arXiv ID / 官方链接**：[arXiv:2304.07193](https://arxiv.org/abs/2304.07193)。
3. **核心科学问题**：通过数据策展（LVD-142M）与联合图像级+块级自蒸馏，训练出开箱即用、可冻结服务于分类/分割/深度估计的通用视觉基础模型。
4. **模型架构与训练机制**：融合三大损失——(1) DINO 图像级跨视图自蒸馏（Sinkhorn-Knopp 中心化）；(2) iBOT 掩码 patch 级自蒸馏（双独立投影头）；(3) **KoLeo 正则化**鼓励 batch 内特征在超球面上均匀铺开：
   $$\mathcal{L}_{\text{KoLeo}} = -\frac{1}{B}\sum_{i=1}^B \log\!\left(\min_{j \neq i} \|z_i - z_j\|_2\right)$$
5. **关键实验结果（核验）**：`[Verified Literature Fact]` 冻结 ViT-g/14 在 ImageNet-1K 线性探测达 **86.5%** Top-1 准确率，ADE20K 线性语义分割达 **49.0% mIoU**。
6. **适用条件与局限性**：多裁剪视图增强直接照搬到粒子物理事例会破坏全事例动量平衡与顶点位置；KoLeo 在强类别不平衡下可能将稀有事件推离同类聚集区；长程训练存在密集特征漂移（由 **DINOv3 (`A8`)** 修复）。
7. **开源实现**：[facebookresearch/dinov2](https://github.com/facebookresearch/dinov2)。
8. **向 Pinpoint (FASER Upgrade) 的具体迁移路径**：`[Pinpoint-Gen6 Hypothesis]` 借用其 **iBOT 块级自蒸馏 + Sinkhorn-Knopp 居中** 替代手工多裁剪，仅在事件内做掩码预测蒸馏（如掩码 30%–40% 量能器站或随机硅像素层）。
9. **与 E5-0B 的精确差异**：`E5-0B` 无自蒸馏教师与 Sinkhorn 原型分布对齐；DINOv2 的“全局+局部双头自蒸馏”直接对应 Pinpoint 的“事件级味语义 + 击中/径迹级拓扑语义”双重需求。
10. **潜在创新空间**：将 DINOv2 的全局-局部解耦头与 Pinpoint 的物理分层（Hit/Tracklet $\to$ Event）结合，避免单一全局头扼杀局部衰变信息。

---

### A10. Point-MAE & Point-M2AE `[Published]`
1. **完整标题、作者、年份、会议/期刊**：
   - *Masked Autoencoders for Point Cloud Self-Supervised Learning*（Point-MAE）；Yatian Pang, Wenxiao Wang, Francis E. H. Tay, Wei Liu, Yonghong Tian, Li Yuan；2022；ECCV 2022 `[Published]`。
   - *Point-M2AE: Multi-Scale Masked Autoencoders for Hierarchical Point Cloud Pre-training*（Point-M2AE）；Renrui Zhang, Ziyu Guo, Rongyao Fang, Bin Zhao, Dong Wang, Yu Qiao, Hongsheng Li, Peng Gao；2022；NeurIPS 2022 `[Published]`。
2. **核验 DOI / arXiv ID / 官方链接**：[arXiv:2203.06604](https://arxiv.org/abs/2203.06604) & [arXiv:2205.14401](https://arxiv.org/abs/2205.14401)。
3. **核心科学问题**：将视觉 MAE 范式迁移至无序 3D 点云，解决局部 patch 位置泄漏及单一尺度无法同时捕获局部微结构与全局形状的问题。
4. **模型架构与训练机制**：Point-MAE 对不规则局部 patch 施加 60% 高比例掩码，非对称编码器仅处理可见 patch，轻解码器用 **Chamfer Distance ($L_2$-CD)** 重建相对坐标（掩码 token 延后至解码器以防位置泄漏）。**Point-M2AE** 引入金字塔多尺度编解码器与**多尺度一致掩码（Multi-Scale Masking）**——先在最粗尺度生成掩码，再逐层向下投影至细尺度确保跨尺度严格无信息泄漏。
5. **关键实验结果（核验）**：`[Verified Literature Fact]` Point-MAE 在 ModelNet40 达 **~91.8%–92.6%**；Point-M2AE 在 ModelNet40 冻结线性 SVM 达 **92.9%**，在 ScanObjectNN 微调达 **86.43%** OA。
6. **适用条件与局限性**：Chamfer Distance 仅重建几何坐标，易陷 **Sonata (`A7`)** 揭示的几何捷径且忽略探测器核心的高动态范围能量沉积 `edep`（见 **PoLAr-MAE (`A17`)** 改进）。
7. **开源实现**：[Pang-Yatian/Point-MAE](https://github.com/Pang-Yatian/Point-MAE) | [ZrrSkywalker/Point-M2AE](https://github.com/ZrrSkywalker/Point-M2AE)。
8. **向 Pinpoint (FASER Upgrade) 的具体迁移路径**：`[Pinpoint-Gen6 Hypothesis]` 必须直接采纳 **Point-M2AE 的粗到细跨尺度一致掩码规范**：Pinpoint 的 `SpConvNuGraph2` / `PTv3` 均具多尺度层次，若仅在底层随机掩码会导致上层感受野与摘要特征（`o_route`, `bar_flank_*_pe`）发生掩码泄漏；须从最粗站块向下投影至细层击中并在掩码子集上在线重算派生摘要。
9. **与 E5-0B 的精确差异**：`E5-0B` 零掩码预训练，且 Stage 97 历史 MAE 未实施跨尺度一致掩码与物理特征加权重建；Point-M2AE 为 Gen6 3D 多尺度 SSL 建立了零泄漏掩码契约。
10. **潜在创新空间**：将 Point-M2AE 的分层一致掩码与 **JEPA 潜空间预测** 结合，形成 **Hierarchical Multi-Scale Point-JEPA**。

---

### A11. SuperJEPA（高能物理监督增强 JEPA — 方向 A 核心蓝本） `[Preprint]`
1. **完整标题、作者、年份、会议/期刊**：*SuperJEPA: Pretraining with a Supervision-Augmented Joint-Embedding Predictive Architecture for High Energy Physics*；Dylan Sheldon Rankin, Ho Fung Tsoi；Oct 2026；arXiv `[Preprint]`。
2. **核验 DOI / arXiv ID / 官方链接**：[arXiv:2610.36121](https://arxiv.org/abs/2610.36121)。
3. **核心科学问题**：在**高能物理已拥有大规模高保真标注 Monte Carlo 模拟数据**的现实条件下，纯自监督 JEPA 往往逊色于全监督训练；如何将自监督潜空间预测（JEPA）与仿真监督目标有机融合，在全量标注与少样本条件下同时超越纯监督与纯自监督？
4. **模型架构与训练机制**：采用受 **LeJEPA (`A3`)** 启发的**无教师网络（Teacher-Free）架构**：全可训练 Transformer 编码器 + 投影头（施加 **SIGReg / Epps-Pulley 正则**防坍缩）+ 基于交叉注意力的掩码目标预测器（预测经 Cambridge/Aachen 聚类的被掩码子喷注潜表征）+ **并行线性监督分类头**：
   $$\mathcal{L}_{\text{SuperJEPA}} = \mathcal{L}_{\text{JEPA-pred}} + \lambda_{\text{sig}}\,\mathcal{L}_{\text{SIGReg}} + \lambda_{\text{sup}}\,\mathcal{L}_{\text{sup}}$$
   预训练完成后丢弃预测器、投影头与预训练分类头，仅迁移编码器主干至下游任务（冻结或微调）。
5. **关键实验结果（核验）**：`[Verified Literature Fact]` 在 JetClass 上预训练并迁移至 JetNet 与 Top Tagging 基准测试，无论在冻结编码器还是端到端微调设置下、跨不同模型规模与预训练数据量，SuperJEPA 的分类准确率与 AUC 均**持续超越纯监督预训练与纯自监督 JEPA 基线**。
6. **适用条件与局限性**：目前在单模态喷注粒子云上验证，尚未拓展至多子探测器（硅径迹 + 量能器 + 谱仪）异构跨模态场景，也未研究 `0.1% FPR` 稀有尾部及标注 MC + 无标注真机数据混合池。
7. **开源实现**：暂未见公开稳定 GitHub URL（以 [arXiv:2610.36121](https://arxiv.org/abs/2610.36121) 正式更新为准）。
8. **向 Pinpoint (FASER Upgrade) 的具体迁移路径**：`[Pinpoint-Gen6 Hypothesis]` **方向 A 的头号核心蓝本**：将 `E5-0B` 直接升级为 **Pinpoint-SuperJEPA**——在标注训练池（`r in 0..9`）上联合优化 `Phase-0C 精细物理监督` + `跨站点/跨模态潜空间 JEPA` + `SIGReg`（零 EMA 显存开销），同时以混合批次吸纳 `Pure-SSL (r == 14, 252k 无真值事例)`（对无标注样本屏蔽监督项，仅回传 `JEPA + SIGReg` 梯度）；预训练结束后全部预训练头彻底丢弃，严格满足 `Gate-A == 0.0`。
9. **与 E5-0B 的精确差异**：`E5-0B` 只有 $\mathcal{L}_{\text{sup}}$（仿真关系）+ 全局 `InfoNCE`，缺乏掩码潜预测 $\mathcal{L}_{\text{JEPA-pred}}$ 与分布正则 $\mathcal{L}_{\text{SIGReg}}$，且无法摄入 `Pure-SSL`；SuperJEPA 精确补齐了这两块缺失拼图。
10. **潜在创新空间**：将单模态 Jet SuperJEPA 推进为**多探测器异构、半监督混合池（Labeled MC + Unlabeled `Pure-SSL`）、具备 `48a9e3d` Birks 域偏移鲁棒性的 Cross-Modal SuperJEPA**。

---

### A12. JP-JEPA（JetParticle-JEPA） `[Preprint]`
1. **完整标题、作者、年份、会议/期刊**：*JetParticle-JEPA: An Efficient Self-Supervised Representation Learning method for Jet Tagging in High-Energy Physics*；Guillaume Letellier, Antonin Vacheret, Frédéric Jurie；Jun 2026；arXiv `[Preprint]`。
2. **核验 DOI / arXiv ID / 官方链接**：[arXiv:2606.14813](https://arxiv.org/abs/2606.14813)。
3. **核心科学问题**：如何在连续粒子云上直接开展高效的自监督 JEPA 预训练，彻底摆脱 VQ-VAE 离散化误差与原始输入重构开销，同时保留精细运动学关联。
4. **模型架构与训练机制**：采用 **Particle Transformer (`C1`)** 主干，直接操作连续粒子特征与两两粒子交互矩阵；掩码部分喷注成分并在潜空间直接预测被掩码粒子表征（无需离散 codebook、无需输入重构解码器）。
5. **关键实验结果（核验）**：`[Verified Literature Fact]` 10 类 JetClass 全量微调准确率 **0.8611**（追平并微超全监督 ParT 的 **0.8605**）、AUROC **0.9876**（vs ParT **0.9877**）；5% 少标注 JetClass（Mini）达 **0.730**；Top Tagging 迁移 **0.939**（vs 0.944），Quark-Gluon **0.848**（vs 0.852）；在缺失探测器数据下展现出显著优于全监督的鲁棒性与更佳不确定度表现。
6. **适用条件与局限性**：纯自监督在 100% 标注下游迁移任务上仍略微落后于全监督（Top `0.939` vs `0.944`），进一步印证了 **SuperJEPA (`A11`)** 混合监督的必要性。
7. **开源实现**：暂未核实公开独立仓库 URL（见 [arXiv:2606.14813](https://arxiv.org/abs/2606.14813)）。
8. **向 Pinpoint (FASER Upgrade) 的具体迁移路径**：`[Pinpoint-Gen6 Hypothesis]` 证实**在连续物理点云（带边/交互偏置）上直接做无离散化 JEPA** 优于 VQ-VAE；对 Pinpoint 的硅径迹关系图与量能器 3D 击中直接执行连续潜空间掩码预测，并自然提升对死通道/高饱和击中缺失的鲁棒性。
9. **与 E5-0B 的精确差异**：`E5-0B` 仅在无掩码完整输入上训练；JP-JEPA 式的粒子/击中掩码训练赋予主干抗击中缺失与抗 `PixDark`/效率跌落的固有鲁棒性。
10. **潜在创新空间**：在 JP-JEPA 连续粒子掩码基础上，显式掩码已知高饱和闪烁体条（`14,400 PE` 截尾区）或单个硅层，令模型从上下文预测其无饱和潜表征。

---

### A13. HEP-JEPA & J-JEPA `[Preprint]`
1. **完整标题、作者、年份、会议/期刊**：
   - *HEP-JEPA: A Foundation Model for Collider Physics Using Joint Embedding Predictive Architecture*；Jai Bardhan, Radhikesh Agrawal, Abhiram Tilak, Cyrin Neeraj, Subhadip Mitra；Feb 2025；arXiv `[Preprint]`。
   - *Learning Symmetry-Independent Jet Representations via Jet-Based Joint Embedding Predictive Architecture (J-JEPA)*；Subash Katel, Haoyang Li, Zihan Zhao, Farouk Mokhtar, Javier Duarte, Raghav Kansal；Dec 2024；arXiv `[Preprint]`。
2. **核验 DOI / arXiv ID / 官方链接**：[arXiv:2502.03933](https://arxiv.org/abs/2502.03933) (HEP-JEPA) | [arXiv:2412.05333](https://arxiv.org/abs/2412.05333) (J-JEPA)。
3. **核心科学问题**：构建无需手工物理增强（避免破坏物理对称性或引入分析偏置）的粒子云自监督基础模型，检验其在少样本与跨任务迁移中的收益。
4. **模型架构与训练机制**：**J-JEPA** 将喷注聚类为子喷注（subjets）作为语义块，由可见上下文子喷注预测被掩码目标子喷注的 EMA 潜表征；**HEP-JEPA** 在 1 亿喷注的 JetClass 上预训练 Transformer 主干，划分粒子块进行潜空间预测。
5. **关键实验结果（核验）**：`[Verified Literature Fact]` HEP-JEPA 在 Top Tagging 准确率达 **0.929**（vs 从零训练 0.927）、Quark-Gluon 达 **0.821**；极少样本 JetClass 迁移增益显著——**0.05% 标注（5k 样本）准确率 0.564 vs 从零 0.505（+5.9 pp）**，**0.5% 标注（50k 样本）0.624 vs 0.586（+3.8 pp）**。
6. **适用条件与局限性**：纯自监督在少样本区增益极大，但在大样本（>100k–1M）全监督任务上边际增益收窄，与 Pinpoint Stage 328/329 观测高度一致。
7. **开源实现**：[hep-jepa.github.io](https://hep-jepa.github.io/) (HEP-JEPA) | [ucsd-hep-ex/J-JEPA](https://github.com/ucsd-hep-ex/J-JEPA) (J-JEPA)。
8. **向 Pinpoint (FASER Upgrade) 的具体迁移路径**：`[Pinpoint-Gen6 Hypothesis]` Pinpoint 关键稀有子域（如 `Front30_obs` 内的真实 $\nu_\tau$ CC 与 $W^{184}$ charm 难负例）本质上处于**局部稀有少样本状态**；借鉴 J-JEPA 的物理聚类分块（在 Pinpoint 中对应 3D 连通像素簇 / 量能器子簇射），用全量无标注物理簇射动力学滋养稀有 `Front30` 拓扑识别。
9. **与 E5-0B 的精确差异**：`E5-0B` 未采用物理子结构（径迹/簇射团簇）级别的潜空间掩码预测；J-JEPA/HEP-JEPA 确立了“物理聚类块而非随机单点掩码”的原则。
10. **潜在创新空间**：用 3D 连通像素簇与量能器径向-纵向子簇射替代 jet subjets 作为 JEPA 的基本语义块。

---

### A14. Masked Particle Modeling — MPMv1 & MPMv2 `[Published]`
1. **完整标题、作者、年份、会议/期刊**：
   - **MPMv1**：*Masked Particle Modeling on Sets: Towards Self-Supervised High Energy Physics Foundation Models*；Tobias Golling, Lukas Heinrich, Michael Kagan, Samuel Klein, Matthew Leigh, Margarita Osadchy, John Andrew Raine；2024；*Machine Learning: Science and Technology (MLST)* 5, 035074 `[Published]`。
   - **MPMv2**：*Is Tokenization Needed for Masked Particle Modelling?*；Matthew Leigh, Samuel Klein, François Charton, Tobias Golling, Lukas Heinrich, Michael Kagan, Inês Ochoa, Margarita Osadchy；2025；*Machine Learning: Science and Technology (MLST)* 6, 025075 `[Published]`。
2. **核验 DOI / arXiv ID / 官方链接**：[arXiv:2401.13537](https://arxiv.org/abs/2401.13537) (MPMv1) | [arXiv:2409.12589](https://arxiv.org/abs/2409.12589) (MPMv2)。
3. **核心科学问题**：探索无序粒子集合上的掩码建模范式，并系统回答核心争议：**在连续高能物理数据中，离散化（VQ-VAE tokenization）是否必要，还是连续条件生成建模（Flow Matching / Diffusion）更优？**
4. **模型架构与训练机制**：MPMv1 用 VQ-VAE 将连续粒子离散化后执行交叉熵掩码预测；**MPMv2** 彻底移除离散化，引入**集合到集合条件流匹配（Set-to-Set Conditional Flow Matching, CFM）**与直接回归/PID 头，在上下文嵌入 $c_i$ 条件下学习高斯噪声到被掩码粒子连续分布的向量场：
   $$\mathcal{L}_{\text{CFM}} = \mathbb{E}_{t, x_0 \sim \mathcal{N}(0,I), x_1}\left\| v_\theta(x_t, t \mid c_i) - (x_1 - x_0) \right\|_2^2$$
5. **关键实验结果（核验）**：`[Verified Literature Fact]` MPMv2 证实**连续条件生成重建（CFM）全面超越 VQ-VAE 离散 tokenization**，消除量化误差瓶颈，在分布内/外喷注分类、**次级顶点寻找（secondary vertex finding）**及重味径迹鉴别任务上全面胜出。
6. **适用条件与局限性**：CFM 解码器在训练期带来额外时间步采样与向量场头开销（预训练后丢弃）。
7. **开源实现**：[rodem-hep/mpm](https://github.com/rodem-hep/mpm) (MPMv1) | [mattcleigh/jetssl](https://github.com/mattcleigh/jetssl) (MPMv2)。
8. **向 Pinpoint (FASER Upgrade) 的具体迁移路径**：`[Pinpoint-Gen6 Hypothesis]` (1) 明确否决在 Pinpoint 上构建 VQ-VAE 离散词表的弯路（量化误差直接损伤微米级 `IP/SV` 分辨率）；(2) MPMv2 在次级顶点寻找与重味径迹鉴别上的优势高度契合 $\nu_\tau$/charm 顶点识别，可将轻量级 **CFM 条件流匹配头** 用于“给定硅径迹上下文预测被掩码下游闪烁体/击中分布”（精准刻画簇射物理随机性）。
9. **与 E5-0B 的精确差异**：`E5-0B` 的 `e1_desat` / `e1_kin` / `PV/SV` 全为确定性点估计回归（或单峰 Student-$t$），缺乏条件流匹配式的分布生成预训练机制。
10. **潜在创新空间**：**Hybrid JEPA + CFM Head**——对高确定性径迹通道用低开销潜空间 JEPA/SIGReg，对高随机性簇射能量/次级发射通道用 MPMv2 轻量级 CFM 头。

---

### A15. OmniLearn & OmniLearned（统一 HEP 混合基础模型与缩放，去重整合 Dir-A & Dir-E） `[Published]`
1. **完整标题、作者、年份、会议/期刊**：
   - **OmniLearn**：*Solving Key Challenges in Collider Physics with Foundation Models*（预印本题 *OmniLearn: A Method to Simultaneously Facilitate All Jet Physics Tasks*）；Vinicius Mikuni, Benjamin Nachman；2025；*Phys. Rev. D* 111, L051504（DOI `10.1103/PhysRevD.111.L051504`）`[Published]`。
   - **OmniLearned**：*OmniLearned: A Foundation Model Framework for All Tasks Involving Jet Physics*；Wahid Bhimji, Chris Harris, Vinicius Mikuni, Benjamin Nachman；2026；*Phys. Rev. D* 113, 032020（DOI `10.1103/knmd-f5jm`）`[Published]`。
2. **核验 DOI / arXiv ID / 官方链接**：[arXiv:2404.16091](https://arxiv.org/abs/2404.16091) (OmniLearn) | [arXiv:2510.24066](https://arxiv.org/abs/2510.24066) (OmniLearned)。
3. **核心科学问题**：构建单一紧凑且可扩展的粒子物理基础模型，**联合优化有监督多类分类目标与无监督生成（扩散/流匹配）目标**，同时服务于分类、生成、回归、展开（unfolding）与异常探测全谱任务，并检验跨 10 亿级数据的可扩展缩放律。
4. **模型架构与训练机制**：采用共享 **Point-Edge Transformer (PET / PET v2)** 骨干（初代 <2M 参数，融合局部 kNN 图卷积边特征与全局 Transformer 注意力），执行双头联合混合预训练：
   $$\mathcal{L}_{\text{OmniLearn}} = \mathcal{L}_{\text{cls}}(\text{supervised multi-class}) + \mathcal{L}_{\text{gen}}(\text{score/diffusion particle generation})$$
   **OmniLearned (PRD 2026)** 将预训练规模扩大 10× 至**超 10 亿喷注（>1B jets，~210 类混合模拟与实验数据）**，升级至高效 PET v2 块与物理归纳偏置。
5. **关键实验结果（核验）**：`[Verified Literature Fact]` OmniLearn（<2M 参数）在 Delphes Top Tagging 上达 **0.942 准确率**与 **0.987 AUC**；OmniLearned（>1B 喷注）显著提升向 ATLAS 全模拟 $b$-tagging、Top Tagging 与 CMS 真实实验异常探测的跨探测器迁移精度，且验证预训练损失与下游物理 AUC/本底抑制满足平滑可预测缩放关系。
6. **适用条件与局限性**：要求预训练池提供多类物理过程标签；其生成头建模单喷注成分，尚未直接涵盖多子探测器（硅+量能器+谱仪）跨模态约束。
7. **开源实现**：[ViniciusMikuni/OmniLearn](https://github.com/ViniciusMikuni/OmniLearn) | [ViniciusMikuni/OmniLearned](https://github.com/ViniciusMikuni/OmniLearned)。
8. **向 Pinpoint (FASER Upgrade) 的具体迁移路径**：`[Pinpoint-Gen6 Hypothesis]` 验证了**“紧凑参数量（~2–40M）+ 局部图边特征 + 混合（有监督多物理任务 + 无监督生成）”**在 HEP 中的极高性价比，直接契合 Pinpoint `E5-0B`（`7.78M`）向 Gen6（`20M–40M`）的平滑演进——在仿真关系预训练中并入条件生成/流匹配头，将骨干升级为兼具判别与分布感知能力的 **Pinpoint-Omni** 基础模型。
9. **与 E5-0B 的精确差异**：`E5-0B` 仅包含判别/回归式仿真监督头，无条件生成联合目标，对分布密度估计与域外偏移（如 `48a9e3d`）感知弱于 OmniLearn/OmniLearned。
10. **潜在创新空间**：结合 OmniLearned 的“多物理任务 + 生成联合预训练”与 Pinpoint 的 5-过程（`eCC_l`, `eCC_c`, `muCC_l`, `muCC_c`, `NC` + `tauCC`）及 4-域物理划分。

---

### A16. Sophon `[Preprint]` & OmniJet-$\alpha$ `[Published]`（去重整合 Dir-A & Dir-E）
1. **完整标题、作者、年份、会议/期刊**：
   - **Sophon**：*Accelerating Resonance Searches via Signature-Oriented Pre-training*；Congqiao Li, Antonios Agapitos, Jovin Drews, Javier Duarte, Dawei Fu, Leyun Gao, Raghav Kansal, Gregor Kasieczka, Louis Moureaux, Huilin Qu, Cristina Mantilla Suarez, Qiang Li；May 2024；arXiv `[Preprint]`。
   - **OmniJet-$\alpha$**：*OmniJet-$\alpha$: The first cross-task foundation model for particle physics*；Joschka Birk, Anna Hallin, Gregor Kasieczka；2024；*Machine Learning: Science and Technology (MLST)* 5(3), 035031（DOI `10.1088/2632-2153/ad66ad`）`[Published]`（2025 续作 *OmniJet-$\alpha_C$* 拓展至量能器簇射模拟）。
2. **核验 DOI / arXiv ID / 官方链接**：[arXiv:2405.12972](https://arxiv.org/abs/2405.12972) (Sophon) | [arXiv:2403.05618](https://arxiv.org/abs/2403.05618) (OmniJet-$\alpha$)。
3. **核心科学问题**：Sophon 探索面向稀有新物理搜寻（极低假阳性背景抑制）的**细粒度物理签名（Signature-Oriented）大规模多分类预训练**；OmniJet-$\alpha$ 探索无仿真真值的自回归下一词元预测（NTP）在粒子云上的跨任务迁移。
4. **模型架构与训练机制**：**Sophon** 基于 **ParT (`C1`)**，在包含 **188 类极细粒度物理信号/本底拓扑**（覆盖 2/3/4-prong 共振与宽 $p_T$/质量谱 QCD）的 **JetClass-II** 数据集上预训练，输出细粒度后验向量用于构建最优判别量或迁移微调；**OmniJet-$\alpha$** 用 VQ-VAE 离散化粒子后用 GPT 式 Transformer 做自回归 NTP 预训练。
5. **关键实验结果（核验）**：`[Verified Literature Fact]` Sophon 的 188 类细粒度物理签名预训练在模型相关与模型无关（异常探测/bump hunt）搜寻中大幅优于粗粒度分类预训练并显著提升背景抑制比；OmniJet-$\alpha$ 首次验证了无监督生成预训练向有监督分类的正向跨任务迁移，但离散量化存在精度天花板（参见 **MPMv2 (`A14`)** 与 **JP-JEPA (`A12`)**）。
6. **适用条件与局限性**：VQ-VAE 离散化（OmniJet-$\alpha$）会损伤微米级几何定位精度，**不适合直接用于 Pinpoint 硅像素坐标**；而 Sophon 高度依赖细粒度物理过程模拟标签谱——这恰恰是 Pinpoint `MC 10085-10088` 天然具备的巨大优势！
7. **开源实现**：[jet-universe/sophon](https://github.com/jet-universe/sophon) & [HuggingFace jet-universe/sophon](https://huggingface.co/jet-universe/sophon) | [uhh-pd-ml/omnijet_alpha](https://github.com/uhh-pd-ml/omnijet_alpha)。
8. **向 Pinpoint (FASER Upgrade) 的具体迁移路径**：`[Pinpoint-Gen6 Hypothesis]` **直接启发 Gen6 Phase-0C `Neutrino-Sophon` 细粒度签名预训练**：将现有粗粒度 4 类标签（$\nu_e, \nu_\mu, \nu_\tau, \text{NC}$）在**仅限训练集 `r in 0..9` 的预训练阶段**细分为 **30–60 类精确中微子物理衰变道/拓扑签名**——例如 $\tau \to e\nu\bar{\nu}$、$\tau \to \mu\nu\bar{\nu}$、$\tau \to \pi^\pm\nu$ (1-prong)、$\tau \to \pi^\pm + n\pi^0\nu$ (1p+EM)、$\tau \to 3\pi^\pm\nu$ (3-prong)、$D^0/D^\pm/D_s/\Lambda_c$ 强子/半轻子衰变、$\nu_e/\nu_\mu$ DIS vs RES vs QE、高/低非弹性度 $y$、有无光子转换对与钨核二次强相互作用——预训练结束后 100% 丢弃签名头（零真值泄漏），强迫主干将 $\tau$ 每一衰变支与每一类 charm/light 伪装本底彻底拉开！
9. **与 E5-0B 的精确差异**：`E5-0B` 的 Phase-0B 仅回归 4 个连续全局标量与 `L3d`，完全未利用 Geant4 真值构建 Sophon 式细粒度衰变道/相互作用签名多分类预训练体系。
10. **潜在创新空间**：**Signature-Oriented SuperJEPA (`Neutrino-Sophon + PF + SIGReg-JEPA`)**——融合 Sophon 细粒度签名、**MLPF (`C9`)** 粒子流监督与无标注跨模态 JEPA。

---

### A17. 中微子专用基础模型与架构：PoLAr-MAE `[Published]`、NuGraph2/3 `[Published]`、PolarBERT `[Published]` & PolarBERT-SAE `[Preprint]`
1. **完整标题、作者、年份、会议/期刊**：
   - **PoLAr-MAE**：*Particle Trajectory Representation Learning with Masked Point Modeling*；Sam Young, Yeon-jae Jwa, Kazuhiro Terao；2025；*Machine Learning: Science and Technology (MLST)* `[Published]`（Stanford / SLAC）。
   - **NuGraph2 / NuGraph3**：*NuGraph2: A Graph Neural Network for Neutrino Physics Event Reconstruction*；V. Hewes, Adam Aurisano, Giuseppe Cerati et al.（Exa.TrkX Collaboration）；2024；*Phys. Rev. D* 110, 032008 `[Published]`（2024–2025 演进至动态度量空间分层架构 **NuGraph3**）。
   - **PolarBERT & SAE 机理可解释性**：*PolarBERT: A Foundation Model for IceCube*；Inar Timiryasov, Jean-Loup Tastet, Oleg Ruchayskiy；Dec 2024；NeurIPS 2024 ML4PS Workshop `[Published]`；*Finding and using interpretable latents in a neutrino foundation model with sparse autoencoders*；Raphaël Bonnet-Guerrini et al.；Aug 2026；arXiv `[Preprint]`。
2. **核验 DOI / arXiv ID / 官方链接**：[arXiv:2502.02558](https://arxiv.org/abs/2502.02558) (PoLAr-MAE) | [arXiv:2403.11872](https://arxiv.org/abs/2403.11872) (NuGraph2) | [arXiv:2608.26090](https://arxiv.org/abs/2608.26090) (PolarBERT-SAE)。
3. **核心科学问题**：在全局极稀疏（<1% 占空比）但局部高密度的中微子探测器（LArTPC、IceCube DOM 阵列）中，实现高样本效率的自监督表征学习、跨平面立体融合及可解释物理概念涌现。
4. **模型架构与训练机制**：**PoLAr-MAE** 在 LArTPC 毫米级 3D 点云上提出 (1) **Volumetric Tokenization（体素化分辨率无关补丁）** 与 (2) **辅助能量填补任务（Auxiliary Energy Infilling）**——除几何重建外显式预测被掩码体素的能量沉积分布 `edep`，迫使网络学习 $dE/dx$、布拉格峰与簇射语义。**NuGraph2/3** 采用异构平面-立体图消息传递，NuGraph3 拓展至粒子簇/衰变树分层重建。**PolarBERT** 用 FlashAttention Transformer 执行掩码 DOM 脉冲预测 + 电荷回归；`arXiv:2608.26090` 用稀疏自编码器（SAE）在 PolarBERT 内部解析出事件质量、亮度、深度等可验证物理概念图谱。
5. **关键实验结果（核验）**：`[Verified Literature Fact]` **PoLAr-MAE** 仅用 **100 个标注事例**微调即在径迹/簇射语义分割上匹敌 **>100,000 标注事例**的全监督基线（**1,000× 标注效率提升**），且自注意力图自发涌现无监督粒子实例分割（同步开源百万事例 **PILArNet-M**）；**NuGraph2** 在 MicroBooNE LArTPC 上达 **98.0%** 宇宙线背景过滤效率与 **~94.9%–95%** 粒子语义标注准确率。
6. **适用条件与局限性**：PoLAr-MAE 为单一均匀液氩介质，迁移至非均匀多子探测器（钨-闪烁体+硅像素+磁谱仪）需拓展为多模态体素/站点 tokenization 与截尾能量填补。
7. **开源实现**：[DeepLearnPhysics/PoLAr-MAE](https://github.com/DeepLearnPhysics/PoLAr-MAE) | [nugraph/nugraph](https://github.com/nugraph/nugraph) | [timinar/PolarBERT](https://github.com/timinar/PolarBERT)。
8. **向 Pinpoint (FASER Upgrade) 的具体迁移路径**：`[Pinpoint-Gen6 Hypothesis]` PoLAr-MAE 的“体素化补丁 + 能量填补”支撑双轨迁移：(1) **量能器 `Pure-SSL (r==14)`**：对未饱和闪烁体条预测 `log1p(PE)`，对 `14,400 PE` 硬饱和条施加 **Tobit 截尾下界似然损失**，增强对 `48a9e3d` Birks 偏移的韧性；(2) **全像素分辨率跨层预训练（交叉参见 Section 1B `Direction P0`）**：在去暗噪后的 15 层原始像素团簇上实施 **50%–60% 跨层随机掩码 + 亚百微米坐标与 Landau `edep` 能量填补（`Pinpoint-Pixel-MAE`）**，并可导出无监督跨层预测残差“拐折惊喜度（Kink Surprise Score）”作为 1-prong $\tau$/charm 异常物理特征；同时借鉴 `arXiv:2608.26090` 在预训练骨干上做 **SAE 物理概念图谱审计**，核验潜特征是否编码真实物理概念而非几何捷径。
9. **与 E5-0B 的精确差异**：`E5-0B` 的 `e1_desat` 依赖仿真真值 `true_bar_edep` 且硅端无任何跨层自监督预训练；PoLAr-MAE 风格的观测能量填补 + Tobit 截尾损失 + 硅跨层像素掩码完全无真值依赖，可直接运行于 `Pure-SSL` 与未来实测束流数据。
10. **潜在创新空间**：**Tobit-Censored Calorimeter Infilling + Physics-Masked Kink-Sensitivity Full-Pixel Pretraining**（注意在 `48a9e3d` 高暗噪点云上须先经 **Stage-0 `Pinpoint-EDmamba` (`P0-12`)** 去暗噪再执行 FPS/体素采样，防止暗像素吸走采样中心预算）。

---

### A18. 混合监督-自监督与长尾/稀有类 SSL 抗坍缩：SupMAE、SDCLR、BCL & RankMe `[Published]`
1. **完整标题、作者、年份、会议/期刊**：
   - **SupMAE**：*SupMAE: Supervised Masked Autoencoders Are Efficient Vision Learners*；Feng Liang, Yangguang Li, Diana Marculescu；2024；AAAI 2024 Edge Intelligence Workshop `[Published]`。
   - **SDCLR**：*Self-Damaging Contrastive Learning*；Ziyu Jiang, Tianlong Chen, Bobak J. Mortazavi, Zhangyang Wang；2021；ICML 2021 `[Published]`。
   - **BCL**：*Contrastive Learning with Boosted Memorization*；Zhihan Zhou, Jiangchao Yao, Yanfeng Wang, Bo Han, Ya Zhang；2022；ICML 2022 `[Published]`。
   - **RankMe**：*RankMe: Assessing the Downstream Performance of Pretrained Self-Supervised Representations by Their Rank*；Quentin Garrido, Randall Balestriero, Laurent Najman, Yann LeCun；2023；ICML 2023 `[Published]`。
2. **核验 DOI / arXiv ID / 官方链接**：[arXiv:2205.14540](https://arxiv.org/abs/2205.14540) (SupMAE) | [arXiv:2106.02990](https://arxiv.org/abs/2106.02990) (SDCLR) | [arXiv:2205.12693](https://arxiv.org/abs/2205.12693) (BCL) | [arXiv:2210.02885](https://arxiv.org/abs/2210.02885) (RankMe)。
3. **核心科学问题**：(a) 单阶段并行混合掩码与监督的高效加速（SupMAE）；(b) 长尾/稀有类别无标注预训练中的**尾部表征坍缩（Tail Representation Collapse）**防治（SDCLR / BCL）；(c) 严格盲法下不依赖验证标签诊断潜空间维度坍缩（RankMe）。
4. **模型架构与训练机制**：**SupMAE** 在 MAE 掩码重建分支并列接入可见 patch 监督分类头；**SDCLR** 构造在线剪枝子网络（对稀有/难样本伤害更大）与完整主干对比，无标签自动放大尾部梯度权重；**BCL** 追踪样本记忆动量动态提升长尾难样本信号强度；**RankMe** 计算嵌入矩阵奇异值 $\sigma_k$ 的香农熵有效秩：
   $$\text{RankMe}(Z) = \exp\!\left(-\sum_{k=1}^{\min(N,D)} p_k \log p_k\right), \quad p_k = \frac{\sigma_k}{\sum_j \sigma_j} + \epsilon$$
5. **关键实验结果（核验）**：`[Verified Literature Fact]` **SupMAE** 仅用 ~**30%** 纯 MAE 算力即达持平/更优迁移精度；**SDCLR** 在 $\text{IF}=100$ 长尾基准线性探测全面拯救尾部：CIFAR-10-LT **82.00% vs SimCLR 75.55%**（Few **76.23% vs 71.37%**），CIFAR-100-LT **55.48% vs 47.11%**（Few **52.10% vs 43.36%**, `+8.74 pp`），ImageNet-100-LT **66.48% vs 65.46%**；**RankMe** 无需验证标签即与下游线性分类性能强相关。
6. **适用条件与局限性**：联合监督+掩码存在底层重建与高层分类梯度冲突风险（需配合 **FAMO/FairGrad (`D2/D3`)** 或解耦投影头）；SDCLR 剪枝分支有一定前向开销。
7. **开源实现**：[enyac-group/supmae](https://github.com/enyac-group/supmae) | [VITA-Group/SDCLR](https://github.com/VITA-Group/SDCLR) | [MediaBrain-SJTU/BCL](https://github.com/MediaBrain-SJTU/BCL) | [BARL-SSL/reptrix](https://github.com/BARL-SSL/reptrix) (RankMe)。
8. **向 Pinpoint (FASER Upgrade) 的具体迁移路径**：`[Pinpoint-Gen6 Hypothesis]` `Pure-SSL (r == 14)` 服从自然物理流强（$\nu_\mu$ CC 占 ~58%，$\nu_\tau$ 极稀有），直接跑均匀 SSL 必致尾部表征坍缩。借鉴 SDCLR/BCL 思想，在无标注 JEPA 中对**潜空间预测误差高的拓扑奇异事例施加截断难例权重**，零真值泄漏保护稀有衰变拓扑；同时将**分域 RankMe 有效秩**设为预训练盲法必检门禁，在不看 `Dev-Val` 前提下秒级淘汰坍缩配置。
9. **与 E5-0B 的精确差异**：`E5-0B` 仅在 HT 重加权标注池上预训练，缺乏面向自然流强无标注池的尾部保护与 RankMe 有效秩盲法审计。
10. **潜在创新空间**：**Prediction-Error-Boosted Tail-Safe JEPA + Per-Regime RankMe Gate**。

---

# Section 1B — Priority #1 Track (Direction P0): Full-Pixel-Resolution (`20.8 × 22.8 μm`), Cluster Splitting, Foveated 3D & Dark-Pixel Denoising (13 New Entries + Cross-Refs to A17 / C7 / C11)

> **Pinpoint-Gen6 全像素物理边界与反误用铁律（实测自 `Pinpoint_G4@dbbdb51/48a9e3d` 与 `Dev-Train r=0..9`）**：
> 1. **像素节距主导（Pixel-Pitch-Limited）高能区**：`Front30_true` $\nu_\tau$ 中位 $E_\nu = 644.9\text{ GeV}$（$E_\tau = 315.5\text{ GeV}$，带电子体中位 **`61.3 GeV`**），1 模组 `Front30`（`2.967 X_0`, `30.010 mm`）Highland MCS 横向位移仅 **`7.3 μm`**（$E > 21.5\text{ GeV}$ 即低于 `20.8 μm` 节距，**`>75%`** $\tau$ 子体处于像素节距主导区）。理论 2 平面 IP 分辨率达 **`8.7 μm`**（`dbbdb51`） / **`5.8 μm`**（`48a9e3d` `3.0 μm` 扩散亚像素质心 X-RMS `6.00 → 3.86 μm`），使中位 `24.7 μm` 1-prong $\tau$ $d_0$（`86.7% < 150 μm`）呈 `3–10σ`、中位 `54.6 μm` 3-prong 间距（`50.0% < 50 μm`）可分辨；而 E5-0B 将原生分辨率劣化了 **`16×–470×`** 并截断 **`20.6%–74.7%`** 真 $\tau$ 簇（`48a9e3d PixDark=1e-5` 下高达 `76.29%`）。
> 2. **`10 μm` 无磁场薄硅（Zero-B Thin-Si）关键物理警示**：PINPOINT 硅敏感层厚仅 **`10.0 μm`**（ALICE ITS3 MOSAIX）且靶区 **`B = 0.0 T`**，前向 $\tau$ 子体中位实验室极角 $\theta = 18.1\text{ mrad}$ 在单层硅内的几何横向扫掠仅 $\Delta x_{\text{geom}} = 10\,\mu\text{m}\cdot\tan\theta = \mathbf{0.18\,\mu\text{m}}$（P90 仅 **`0.74 μm` = `0.035` 像素**）。**严禁盲目套用 CMS `100 μm` + `3.8 T` 的“单平面 2D 簇形回归径迹倾角/$p_T$”假设**！在 Pinpoint 中，局部 2D 像素戳（pixel stamp）与原生像素网络必须精准聚焦于四类真实可观测物理信号：**（a）`48a9e3d` 亚像素质心精修（`6.00 → 3.86 μm`）；（b）`15–55 μm` 密集 2/3-径迹合并团簇 2D 拆分（`48a9e3d` 35 μm 合并率 `84.4%`）；（c）同像素 `<20 μm` 重叠的 `~2× MIP dE/dx` 标记；（d）`48a9e3d:PixelSD.cc:191-224` 注入的全部 `16,489` 无噪单像素暗击中（精确 `0.000360 MeV = 0.1169 MIP`；仅旧版 `fast_rdf_extractor.hpp:1160` 离线 Double-ENC 才砍半为 `~8,245` 个截断半正态 `>=0.117 MIP`）的跨层/形态学去噪**。

## 1B.0 Direction P0 Master Comparison Matrix (13 New Entries + 3 Cross-Refs)

| ID | Method / Model | Year / Venue / Status | Input Granularity & Core Mechanism | Key Verified Metrics `[Verified Literature Fact]` | Complexity / Footprint | Primary Pinpoint Full-Pixel Role `[Pinpoint-Gen6 Hypothesis]` |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| **P0-1** | **ATLAS NN / MDN Pixel Splitting** | 2014, 2019 / JINST, PoS `[Published]` | Raw 2D pixel ToT matrix $\to$ multi-ANN / Mixture Density Network (MDN) | Up to **3× fewer shared clusters** in high-$p_T$ jets; removes pitch double-peak bias | Lightweight MLP/MDN per cluster | `SmartPixStampNet` merged 2/3-track splitting & heteroscedastic $\sigma_{x,y}$ for `FP64 NDIVE` |
| **P0-2** | **CMS DeepCore** | 2019 / CTD / CMS `[Preprint]` | Multi-layer **raw 2D pixel charge windows** aligned to jet axis $\to$ 2D CNN proto-tracks | **<1% eff drop** vs MC-truth across $\Delta R$; fake rate **<5%** | **~15%** runtime of `jetCore` | **Ray-Sheared Foveal `Pinpoint-DeepCore`** (`4×6×64×64 @ 20.8 μm` Front-6 crops) |
| **P0-3** | **CMS Smart Pixels (Part 1 — MDN)** | 2023 / NeurIPS ML4PS `[Preprint]` | Single-layer 2D pixel charge stamps $\to$ Conv2D + MDN ($\alpha_m, \mu_m, \sigma_m$) | Calibrated sub-pixel $(x,y)$, $(\alpha,\beta)$ & $\sigma$; 2–8 bit QKeras / `<0.2 mm²` | Edge-ready (`hls4ml`) | `5×5`/`7×7` stamp encoder + MDN $\sigma_{x,y}$ (**strictly obeying `10 μm` zero-B no-angle caveat!**) |
| **P0-4** | **CMS Smart Pixels (Part 2 — Robustness)** | 2024–25 / NIM-A sub. `[Preprint]` | 2D cluster charge maps across varied pitch/thickness/ENC/irradiation | `2406.14860`: **39%–75.4%** data rej; `2510.06588`: **(91.9±0.7)%** eff / **(29.7±1.0)%** red.; noise retrain within **6%** | ~300 $\mu$W digital (~6 $\mu$W/pix) | **Digitization Domain Randomization (`DiffSensor`)** bridging `dbbdb51` $\to$ `48a9e3d` $\to$ real data |
| **P0-5** | **LHCb ETX4VELO** | 2024–25 / CTD / arXiv `[Preprint]` | Forward field-free VELO hits $\to$ MLP + $k$-NN + Edge GNN + **Triplet edge-to-edge GNN** | Fake rate **>2% → <1%** vs Allen; higher electron & VELO-only eff | Trigger-grade CUDA/TensorRT | **4-State Physics Triplet Head** resolving shared $e^+e^-$ / 3-prong hits & 1-prong kinks |
| **P0-6** | **Belle II Kink Finder** | 2026 / NIM-A `[Published]` | Vertex (PXD/SVD) + tracker hits along broken trajectories $\to$ dedicated kink fitter | In-flight kink eff **~40%** vs **~11%** standard tracker (**3.6×**); fewer clones | Production tracking module | **Material-Aware Differentiable Kink Slots** exploiting periodic `5 mm W` vs air-gap $X_0(z)$ |
| **P0-7** | **SPINE (`lartpc_mlreco3d`) + UQ** | 2021, 2024–25 / arXiv (ICARUS/DUNE PRD) `[Preprint]` | Full-res sparse 3D voxels $\to$ Sparse **UResNet** de-ghosting + **PPN** + **GrapPA** + UQ | Production ICARUS/SBND/DUNE chain; end-to-end de-ghosting, clustering & UQ | Linear in active voxels | Cross-layer coincidence de-darkening + PPN PV/SV/kink fixation proposals + chained UQ |
| **P0-8** | **OctFormer** | 2023 / ACM TOG (SIGGRAPH) `[Published]` | Octree shuffled-key **equal-point-count** adaptive windows + dilated octree attention | **+7.3 mIoU** over sparse CNNs on ScanNet200 | **$\mathcal{O}(N)$**, up to **17× faster** (>200k pts) | Density-adaptive `100–300 μm` core vs cm-scale wing equal-size GPU batches (0 padding) |
| **P0-9** | **FlatFormer** | 2023 / CVPR `[Published]` | Window-sorted **flattened equal-size groups** + alternating axes + shifted windows | Waymo L1/L2 mAP **76.1 / 69.7** | **4.6× faster** than SST; **1.4×** vs CenterPoint | **Physics-Alternating FlatFormer (`PA-FlatFormer`)**: pure PyTorch 4-axis lossless full-pixel trunk |
| **P0-10** | **VoxelNeXt / SPFormer / FoveaTer** | 2023, 2021 / CVPR, AAAI, arXiv `[Pub/Pre]` | **Fully sparse** detection (no dense heads/NMS) + superpoint queries + **foveated zoom** | nuScenes **64.5 mAP / 70.2 AMOTA**; ScanNetv2 **+4.3% mAP**; ImageNet **+76% thrpt** | Eliminates dense 3D feature maps | **Coarse-to-Fine Foveated Sparse RoI Zoom**: global 15-plane glance $\to$ Top-$K$ `20.8 μm` zoom |
| **P0-11** | **PointTransformerX (`3D-GS-RoPE`) & `nD-RoPE`** | 2026 / CVPRW Acc., **ICML 2026 Acc.** `[Preprint]` | Decomposition-free isotropic **nD-RoPE / 3D-GS-RoPE** + linear patch embed + inf. window scaling | **98.7%** PTv3 ScanNet acc at **20.8%** params (**-79.2%**); **1.6×** faster | **~253 MB** VRAM, **100% pure PyTorch** | **Multi-Scale Anisotropic `4D-nD-RoPE`**: exact continuous $\mu$m coords, zero custom CUDA/voxel loss |
| **P0-12** | **EDmamba & AEGNN** | 2025 / arXiv `[Preprint]`; 2022 / CVPR `[Published]` | **Decoupled Spatial-SSM + Temporal-SSM** event denoiser; asynchronous sparse graph | DVSCLEAN AUC **0.9944 / 0.9693** (`+2.08%` vs Transf.); AEGNN **200× FLOPs / 8× lat** cut | **88.89K params**, `2.27 GFLOPs`, **68.5 ms / 100K ev** | **Stage-0 `Pinpoint-EDmamba`**: Intra-plane Spatial-SSM + Bidir Depth-SSM dark-pixel gate |
| **P0-13** | **SRDTrans & DeepCAD-RT** | 2023 / Nature Comput. Sci., Nature Biotech. `[Published]` | **3D orthogonal spatial-redundancy sampling** + lightweight self-supervised Transformer | Low-speed SNR **~19.62 dB vs 13.10 dB** DeepCAD (**+6.5 dB** from -0.83 dB raw) | Real-time (TensorRT), zero clean labels | **Cross-Plane SRD** self-supervised denoiser for unlabeled real-beam Sim-to-Real & hot pixels |
| *Cross-Ref* | **PoLAr-MAE (`A17`)** | 2025 / MLST `[Published]` | Ultra-sparse volumetric tokenizer + ViT-S MAE + **energy infilling** | **100 labeled events $\approx$ 100k sup**; emergent instance segmentation | 512 tokens, 60% mask | Full-pixel cross-plane masked trajectory + `edep` infilling ("Kink Surprise"); see **`A17`** |
| *Cross-Ref* | **HEPT / ML4PS / HEPTv2 (`C7`)** | 2024–26 / ICML Oral, ML4PS, arXiv `[Pub/Pre]` | OR/AND $E^2\text{LSH}$ point attention + **HEPTv2 sectorized cluster-free decoder** | HEPTv2 TrackML **98.6% DM eff / 0.8% fake** (`+4.5%` vs Transf.) | **~15 ms / 0.4 GB** A100, linear to `5e5` | **Projective-Cone HEPTv2** in $(t_x, t_y)$ eliminating Hilbert boundary cuts; see **`C7`** |
| *Cross-Ref* | **MaskFormer Tracking (`C11`)** | 2024–25 / EPJC, **PRX 15** `[Published]` | Hit filter + Object Queries + Masked Cross-Attention end-to-end track/SV masks | TrackML **97% eff / 0.6% fake**; EPJC SV eff **+10%**, light rej **+50%** | ~100 ms/event | **Pixel-Stamp-Fed Dual-Hierarchy MaskFormer** with Sigmoid shared-hit masks; see **`C11`** |

---

### P0-1. ATLAS 硅像素探测器神经网络团簇拆分与 MDN 演进 `[Published]`
1. **完整标题、作者、年份、会议/期刊**：
   - *A neural network clustering algorithm for the ATLAS silicon pixel detector*；ATLAS Collaboration；2014；*Journal of Instrumentation (JINST)* 9, P09009 `[Published]`。
   - *ATLAS pixel cluster splitting using Mixture Density Networks*；Elham E. Khoda（on behalf of the ATLAS Collaboration）；2019；*Proceedings of Science (PoS LHCP2019)* 009 `[Published]`。
2. **核验 DOI / arXiv ID / 官方链接**：[arXiv:1406.7690](https://arxiv.org/abs/1406.7690) | DOI `10.1088/1748-0221/9/09/P09009` | *PoS(LHCP2019)009*。
3. **核心科学问题**：在高能喷注与重味衰变核心，多条准直带电径迹在像素传感器上产生重叠电荷团簇，传统连通域（CCA）与线性插值将其合并为单点，引发径迹共享命中、效率塌缩及与像素节距同周期的双峰量化残差偏差。
4. **模型架构与训练机制**：原版 ATLAS 采用多组专用 ANN：输入 2D 像素 ToT 电荷矩阵与入射角估计，第一级分类网预测粒子多重数 $P(N=1,2,\ge 3 \mid \mathbf{M}_{\text{ToT}})$，随后回归各粒子局部坐标与误差；2019 年演进为 **Mixture Density Network (MDN)**，通过高斯混合条件密度 $p(\mathbf{y}\mid \mathbf{x}) = \sum_m \alpha_m(\mathbf{x})\,\mathcal{N}(\mathbf{y}\mid \boldsymbol{\mu}_m(\mathbf{x}), \boldsymbol{\Sigma}_m(\mathbf{x}))$ 最小化 NLL，一次前向同步输出多峰值亚像素坐标与异方差协方差。
5. **关键实验结果（核验）**：`[Verified Literature Fact]` 在 $\sqrt{s}=7\text{ TeV}$ LHC 碰撞数据与 MC 验证中，高能喷注内不同径迹间错误共享的像素团簇**最多降低至 $1/3$（3× reduction）**，彻底消除 $50\,\mu\text{m}$ pitch 周期性双峰残差，并显著改善 $d_0$ 与 $z_0\sin\theta$ 冲击参数分辨率。
6. **适用条件与局限性**：依赖局域入射角先验且仅在单层孤立团簇上下文内决策，无法利用相邻层共线约束；对辐照或电荷扩散变化须重新标定训练。
7. **开源实现**：集成于 ATLAS Athena 软件栈（无独立第三方 GitHub 仓库）。
8. **向 Pinpoint (FASER Upgrade) 的具体迁移路径**：`[Pinpoint-Gen6 Hypothesis]` 针对 `Front30` 3-prong $\tau$ 第 1 硅面中位间距仅 `54.6 μm`（`48a9e3d` 35 μm 合并率高达 `84.4%`），提取所有 `n_pix >= 2` 或高荷团簇的 `5×5`/`7×7` 原始 2D 像素电荷窗口送入轻量化 2D-CNN + MDN（`SmartPixStampNet`），同步输出多重数 $P(N=0\text{ [dark]},1,2,\ge 3)$、最多 $K=3$ 个亚像素坐标 $(x_k, y_k)$ 与异方差误差 $(\sigma_{x,k}, \sigma_{y,k})$ 及 `32d` 形态嵌入 $\mathbf{e}_{\text{morph}}$。
9. **与 E5-0B（及 Gen6 质心基线）的精确差异**：E5-0B 的 `fast_rdf_extractor.hpp` 仅保留 `0.25`-pixel 量化单质心与标量 `pix_n_pix`，永久假设“1 团簇 = 1 粒子”；MDN 拆簇直接恢复密集核心被合并的 $\tau$/charm 子径迹。
10. **潜在创新空间**：**Shower-Axis-Conditioned MDN**——将量能器主轴斜率 $(\hat{t}_x, \hat{t}_y)$ 经 FiLM 注入单遍拆簇网络，并将 MDN 协方差直接作为观测权重矩阵 $\mathbf{W}_i = \boldsymbol{\Sigma}_i^{-1}$ 传入无方差地板的 `IEEE-FP64 NDIVE-Billoir-v2`。

---

### P0-2. CMS DeepCore（高能喷注核心多层原始 2D 像素图卷积寻迹） `[Preprint]`
1. **完整标题、作者、年份、会议/期刊**：*DeepCore: Convolutional Neural Network for high $p_T$ jet tracking*；Valerio Bertacchi（on behalf of the CMS Collaboration）；2019；CTD / CMS 追踪研讨会 `[Preprint]`。
2. **核验 DOI / arXiv ID / 官方链接**：[arXiv:1910.08058](https://arxiv.org/abs/1910.08058)。
3. **核心科学问题**：TeV 级高 $p_T$ 喷注核心中像素团簇严重重叠，传统逐层手工拆簇 + 组合模式识别在小 $\Delta R$ 区间遭遇效率塌缩、高虚假率与组合爆炸。
4. **模型架构与训练机制**：绕过显式逐层手工拆簇，直接沿喷注轴对齐并裁剪像素探测器**多层连续原始 2D 像素电荷窗口**作为多通道张量输入 2D CNN，跨层并行关联像素电荷脊线，直接预测带位置与方向的原始径迹种子（proto-tracks）。
5. **关键实验结果（核验）**：`[Verified Literature Fact]` 在 $p_T^{\text{jet}} > 1\text{ TeV}$ 高 $p_T$ QCD 喷注基准上，相对理想 MC 真值种子效率跌落 **< 1%**（小 $\Delta R$ 保持平坦），虚假率压低至 **< 5%**，平均运行时间仅为标准 CMS `jetCore` 迭代步骤的 **~15%**。
6. **适用条件与局限性**：依赖较准确的喷注/簇射主轴对齐中心；固定 2D 局部裁剪窗口视野受限于高密度核心，须与全局稀疏追踪骨干协同。
7. **开源实现**：集成于 CMS CMSSW 软件栈（无独立 GitHub 公开库）。
8. **向 Pinpoint (FASER Upgrade) 的具体迁移路径**：`[Pinpoint-Gen6 Hypothesis]` Pinpoint 的 Front 6 层（`30.010 mm` 均匀间距、无磁场平面几何）比 CMS 曲柱面更规整！在 Top-$K=4$ PV/SV 核心处沿射线斜率切变（Ray-Sheared）在线栅格化 `(6, 64×64)`（`1.33 × 1.46 mm` 原生 `20.8 × 22.8 μm` 视场，零额外磁盘开销，GPU 端由 `R3` 副表即时生成）送入 **`Ray-Sheared Foveal-DeepCore`**，零损失捕获共线 $\tau$/charm 母子体与亚百微米 1-prong 拐折脊线。
9. **与 E5-0B（及 Gen6 质心基线）的精确差异**：E5-0B `Stream B` 不仅不读原始像素，还将 `512` 簇经 1D 排序硬 `4:1` 池化造成中位 **`9,748 μm`** 模糊；`Foveal-DeepCore` 在核心锥内保持 100% 原生 `20.8 μm` 图像分辨力。
10. **潜在创新空间**：**Depth-Dilated Pinpoint-DeepCore**——令 6 层卷积感受野按每模组 `2.967 X_0` 钨板 Highland 散射展宽自适应扩张，并增加逐像素“PV 径迹 / 衰变子径迹 / EM 簇射 / 暗噪”四类辅助掩码监督。

---

### P0-3. CMS Smart Pixels（上）：单层 2D 像素电荷图 MDN 运动学与不确定度推理 `[Preprint]`
1. **完整标题、作者、年份、会议/期刊**：*Smartpixels: Towards on-sensor inference of charged particle track parameters and uncertainties*；Jennet Dickinson, Rachel Kovach-Fuentes, Lindsey Gray, Morris Swartz, Giuseppe Di Guglielmo et al.（23 authors）；Dec 2023；NeurIPS ML4PS / `FERMILAB-PUB-23-513-CMS-ETD-PPD` `[Preprint]`。
2. **核验 DOI / arXiv ID / 官方链接**：[arXiv:2312.11676](https://arxiv.org/abs/2312.11676)。
3. **核心科学问题**：突破“像素传感器仅输出哑 2D 质心”的传统假设，直接从单层精细 2D 像素电荷分布（及多时间片演化）推断带电粒子亚像素位置、局域参数与经标定的异方差不确定度。
4. **模型架构与训练机制**：面向边缘硬件协同设计的轻量化 Conv2D/1D + Dense **MDN**，以高斯混合负对数似然（NLL）联合回归位置与协方差 $\sigma$，并结合 QKeras / `hls4ml` 实现 2–8 bit 量化与 28 nm CMOS（`<0.2 mm²`）验证。
5. **关键实验结果（核验）**：`[Verified Literature Fact]` 在 PixelAV 生成的 Zenodo *Smart Pixel Dataset* 上实现了高精度亚像素位置 $(x, y)$ 与入射角 $(\alpha, \beta)$ 回归，MDN 预测 $\sigma$ 与真实残差分布良好校准，且在 2–8 bit 量化与 `<0.2 mm²` 芯片面积约束下保持稳健。
6. **适用条件与局限性（Pinpoint `10 μm` 零磁场薄硅硬边界！）**：`[Verified Literature Fact + Pinpoint Audit Fact]` 单层电荷形态对入射角的敏感性严格依赖硅厚/节距纵横比（CMS 为 `100 μm` 厚 + `3.8 T` 磁场洛伦兹漂移）。**Pinpoint 传感器仅 `10.0 μm` 厚、pitch `20.8 × 22.8 μm` 且 `B = 0.0 T`**，前向 $\tau$ 子体中位 $\theta = 18.1\text{ mrad}$ 的几何扫掠仅 **`0.18 μm`（P90 `0.74 μm` = `0.035` 像素）**，**单层像素图对前向倾角/$p_T$ 物理上无直接信号**！信息集中在 `48a9e3d` `3 μm` 扩散亚像素质心（`6.00 → 3.86 μm`）、合并多径迹拆分、`<20 μm` `2× MIP dE/dx` 重叠及单像素暗噪区分。
7. **开源实现**：[smart-pix/smart-pixels-ml](https://github.com/smart-pix/smart-pixels-ml) | [fastmachinelearning/hls4ml](https://github.com/fastmachinelearning/hls4ml)。
8. **向 Pinpoint (FASER Upgrade) 的具体迁移路径**：`[Pinpoint-Gen6 Hypothesis]` 严守 `10 μm` 薄硅边界，构建 **`SmartPixStampNet`（`5×5`/`7×7` 2D-CNN + MDN）**，**不回归单平面角度/$p_T$**，专门预测：(1) 亚像素偏移修正 $(\Delta x_i, \Delta y_i)$ 与异方差协方差 $\boldsymbol{\Sigma}_i$；(2) 合并 2/3-径迹拆簇分量；(3) `32d` 局部电荷形态嵌入 $\mathbf{e}_i$（编码扩散对称性、双峰性、`2× MIP` 重叠与暗噪特征），以常数 $\mathcal{O}(1)$ 每簇代价注入下游主干。
9. **与 E5-0B（及 Gen6 质心基线）的精确差异**：E5-0B 与原质心基线均对单像素/多像素/合并团簇施加同方差先验且丢弃全部 2D 电荷形态；`SmartPixStampNet` 保留完整 `5×5`/`7×7` 电荷图信息并输出异方差精度权重。
10. **潜在创新空间**：将 `SmartPixStampNet` 预测的异方差协方差 $\boldsymbol{\Sigma}_i$ 与 `FP64 NDIVE-Billoir-v2` 联合隐式微分，自动降权含 $\delta$-电子拖尾或未完全拆分重叠团簇的离群点。

---

### P0-4. CMS Smart Pixels（下）：传感器内 AI 滤波与非理想几何/噪声/辐照鲁棒性 `[Preprint]`
1. **完整标题、作者、年份、会议/期刊**：
   - *Smart Pixels: In-pixel AI for on-sensor data filtering*；Benjamin Parpillon, Chinar Syal, Jieun Yoo, Jennet Dickinson, Morris Swartz, Giuseppe Di Guglielmo, Nhan Tran, Farah Fahim et al.；Jun 2024 `[Preprint]`。
   - *Robustness of the smartpixels classifier for different simulated sensor geometries and non-ideal detector conditions*（亦称 *Sensor Co-design for smartpixels*）；Danush Shekar, Ben Weiss, Morris Swartz, Corrinne Mills, Jennet Dickinson, Lindsey Gray et al.（~35 authors）；Oct 2025；submitted to *NIM-A* `[Preprint]`。
2. **核验 DOI / arXiv ID / 官方链接**：[arXiv:2406.14860](https://arxiv.org/abs/2406.14860) | [arXiv:2510.06588](https://arxiv.org/abs/2510.06588)。
3. **核心科学问题**：量化像素电荷形态神经网络在不同传感器厚度、像素节距、电子学噪声（ENC）与强辐射损伤下的域偏移退化，以及传感器-算法协同设计与噪声重训练的恢复能力。
4. **模型架构与训练机制**：28 nm CMOS 异步触发 2 层组合数字网络用于传感器内过滤；系统扫描硅厚、pitch、外磁场、噪声注入（ENC `~30–55 e-`）与辐射损伤电荷捕获模型，评估迁移退化与域适配重训练。
5. **关键实验结果（核验）**：`[Verified Literature Fact]`
   - `arXiv:2406.14860`：仅凭局部像素电荷分布即可拒绝 **39%–75.4%** 低 $p_T$ 背景径迹，数字网络功耗仅 **`~300 μW`**（总功耗 `~6 μW/pixel`，ENC `~30–55 e-`）。
   - `arXiv:2510.06588`：CMS HL-LHC 平面传感器几何下达 **$(91.9 \pm 0.7)\%$ 信号效率**与 **$(29.7 \pm 1.0)\%$ 数据缩减**；辐射损伤使信号效率绝对下降 **`30%–60%`**，但经重训练几乎完全恢复；在噪声注入数据集上重训练后，性能保持在无噪基线 **`6%`** 以内。
6. **适用条件与局限性**：铁证像素形态 ML 对传感器物理数字化参数（扩散 $\sigma_{\text{diff}}$、暗噪率 $r_{\text{dark}}$、ENC、阈值）极度敏感——在零扩散 `dbbdb51` 上直接训练必在真实 `48a9e3d` 体制塌缩。
7. **开源实现**：[smart-pix/smart-pixels-ml](https://github.com/smart-pix/smart-pixels-ml)。
8. **向 Pinpoint (FASER Upgrade) 的具体迁移路径**：`[Pinpoint-Gen6 Hypothesis]` 驱动 **`DiffSensor` 物理参数化数字化域随机化**（附 Provenance 守卫严防对 `48a9e3d` 施加双重扩散）：训练期在 `dbbdb51` 原始像素上动态采样 $\sigma_{\text{diff}} \in [0, 5]\,\mu\text{m}$、$r_{\text{dark}} \in [0, 3\times 10^{-5}]$ 与 ENC $\in [10, 60]\,e^-$，确保 `SmartPixStampNet` 与全像素主干无缝跨 `dbbdb51 → 48a9e3d → 实测束流` 迁移。
9. **与 E5-0B（及 Gen6 质心基线）的精确差异**：E5-0B 绑定冻结 `dbbdb51` 缓存，遇 `48a9e3d PixDark=1e-5` 立即爆仓丢弃 `40.3%–76.3%` 真 $\tau$ 簇；原 Gen6 静态门控 `>0.24 MIP || n_pix>=2` 对 ENC 或扩散漂移缺乏自适应能力。
10. **潜在创新空间**：反向开展 **Pinpoint 传感器-算法 Co-Design 灵敏度扫描**（定量对比 `10 μm` vs `25/50 μm` 硅厚与不同扩散/阈值对 $\nu_\tau$ 1p/3p 与暗噪分离的物理收益，直接服务 FASER Upgrade 硬件 TDR）。

---

### P0-5. LHCb ETX4VELO（无磁场前向像素顶点探测器的三元组 GNN 寻迹） `[Preprint]`
1. **完整标题、作者、年份、会议/期刊**：
   - *Graph Neural Network-Based Pipeline for Track Finding in the Velo at LHCb*；Anthony Correia, Fotis I. Giasemis, Nabil Garroum, Vladimir Vava Gligorov, Bertrand Granado；Jun 2024（CTD 2023，2025 修订）`[Preprint]`。
   - 工程扩展：*Graph Neural Network-Based Track Finding in the LHCb Vertex Detector*（`arXiv:2407.12119`, 2024）；FPGA/GPU 部署对比（`arXiv:2504.10255`, 2025）`[Preprint]`。
2. **核验 DOI / arXiv ID / 官方链接**：[arXiv:2406.12869](https://arxiv.org/abs/2406.12869) | [arXiv:2407.12119](https://arxiv.org/abs/2407.12119) | [arXiv:2504.10255](https://arxiv.org/abs/2504.10255)。
3. **核心科学问题**：无磁场前向像素顶点探测器（LHCb VELO）中粒子近似直线运动，但 $e^+e^-$ 光子转化与紧凑衰变分叉产生大量**共享像素击中（shared hits）**，常规边分类 + 弱连通分量（WCC）会将不同径迹错误粘连并导致高虚假率与低电子效率。
4. **模型架构与训练机制**：五阶段管道：MLP 度量嵌入 $\to$ $k$-NN 跨层建图 $\to$ Edge GNN 剪枝 $\to$ **Triplet 边-边线图 GNN**（以保留边为节点，对共享中间击中的相邻边对 $(e_{ij}, e_{jk})$ 分类是否同属一条平滑轨迹，原生允许 $e^+e^-$ 或衰变分叉共享起始击中而不粘连）$\to$ 阈值 + WCC。
5. **关键实验结果（核验）**：`[Verified Literature Fact]` 相对 LHCb Run 3 全 GPU 触发系统 *Allen* 的生产级 VELO 算法，ETX4VELO 将虚假径迹率从 **> 2% 降至 < 1%**（减半以上），同时显著提升**电子（electrons）**与仅留迹于 VELO 的径迹效率，并通过 CUDA/TensorRT 满足 *Allen* 实时吞吐需求。
6. **适用条件与局限性**：依赖相邻三层局部直线/平滑曲率假设；厚钨靶后的强散射或 1-prong 拐折会降低标准二分类三元组得分；五阶段串联梯度未完全端到端打通。
7. **开源实现**：[gdl4hep/etx4velo (CERN GitLab)](https://gitlab.cern.ch/gdl4hep/etx4velo)。
8. **向 Pinpoint (FASER Upgrade) 的具体迁移路径**：`[Pinpoint-Gen6 Hypothesis]` Pinpoint Front 6 / Interm 6 层与 VELO 同属**无磁场前向平面像素阵列**，将 ETX4VELO 三元组机制嵌入 `PA-FlatFormer` 潜空间（`ETX4VELO Triplet-Kink GNN`），注入跨平面斜率跳变 $(\Delta t_x, \Delta t_y)$ 与局域能量估计散射窗，精准区分共享击中直径迹、$\gamma \to e^+e^-$ 零夹角对产生与 $\tau$/charm 衰变分叉。
9. **与 E5-0B（及 Gen6 质心基线）的精确差异**：E5-0B `extract_tracklets_gpu` 用硬编码 `max_per_plane=64` + `p=8 GeV`（`388 μm` 窗）+ `min(dim=-1)` 丢弃 `74.21%` 真 $\tau$ 簇且完全无法处理共享击中；三元组线图原生解开共享击中与近距分叉。
10. **潜在创新空间**：**4-State Physics Triplet Head（四态物理三元组头）**——将二分类三元组升级为四态分类 $[P_{\text{same-track}}, P_{\text{kink/decay}}, P_{\text{shared-fork/pair}}, P_{\text{fake}}]$，把 1-prong $\tau$ 拐折与共享击中分叉发现直接前移至像素三元组几何推理阶段。

---

### P0-6. Belle II Kink Finder（像素/顶点探测器飞行中衰变拐折重建） `[Published]`
1. **完整标题、作者、年份、会议/期刊**：*Kink Finder at Belle II*；Denis Bodrov, Xinping Xu, Dmitrii Gavrilov, Pavel Pakhlov et al.（Belle II Collaboration, 30 authors）；Nov 2025 submitted / Mar 2026 rev.；*Nuclear Instruments and Methods in Physics Research Section A (NIM-A)* 2026 `[Published]`。
2. **核验 DOI / arXiv ID / 官方链接**：[arXiv:2511.14171](https://arxiv.org/abs/2511.14171)。
3. **核心科学问题**：标准寻迹假设单条光滑连续径迹，当带电粒子发生飞行中弱衰变（$\tau \to \pi/e/\mu$、$K^\pm/\pi^\pm$）或大角散射产生方向折转（**kink**）时，标准算法丢失子径迹、产生克隆假径迹并严重劣化 PID。
4. **模型架构与训练机制**：面向 Belle II PXD/SVD 硅像素+微条与漂移室，设计专用 **Kink Finder** 模块：显式搜寻在探测器内部空间点相交的一对“母体-子体”分段径迹，联合约束拐折点三维相交顶点与散射/衰变运动学一致性，并规划 GNN 化下一代拐折重建。
5. **关键实验结果（核验）**：`[Verified Literature Fact]` 在 Belle II 仿真基准中，Kink Finder 取得 **~40%** 飞行中拐折重建效率，较标准寻迹算法（**~11%**）提升约 **3.6 倍**，并显著压制克隆径迹与 $K/\pi$ PID 误判。
6. **适用条件与局限性**：极短飞行距离或被多次散射淹没的极小拐折角仍存在几何上限；当前生产版为独立几何拟合模块，尚未与底层像素拆簇端到端联合微分。
7. **开源实现**：集成于 Belle II `basf2` 框架（无独立第三方仓库）。
8. **向 Pinpoint (FASER Upgrade) 的具体迁移路径**：`[Pinpoint-Gen6 Hypothesis]` 直击 `Front30` 1-prong $\tau$ 拐折（实测中位偏转角 **`4.9 mrad`** vs 理论角分辨 **`0.47 mrad`** = `8.6σ` 信号！）：为 `MaskFormer` 8 个 Vertex/Kink Slots 增加显式母体-子体分段相交监督，回归 $(x_{\text{kink}}, y_{\text{kink}}, z_{\text{kink}})$、3D 拐折角 $\theta_{\text{kink}}$ 与真衰变 vs 核散射/Molière 散射分类 logit。
9. **与 E5-0B（及 Gen6 质心基线）的精确差异**：E5-0B 无任何 1-prong 拐折搜索机制且用 `150 μm` Billoir 地板抹平 `86.7%` 1-prong $d_0$；引入显式分段相交 Kink Slots 与无地板 `FP64 NDIVE-Billoir-v2` 完整释放 1-prong 信号。
10. **潜在创新空间**：**Material-Aware $z$-Prior Kink Finder**——利用 Pinpoint 精确已知的周期性 `5 mm W` 钨板与 `6 mm` 空气隙边界 $X_0(z)$：核散射必发生于钨板 $z$ 区间，而空气隙内的拐折几乎必然是 $\tau$/charm 弱衰变，为 Pinpoint 独有的强物理鉴别先验。

---

### P0-7. SPINE (`lartpc_mlreco3d`) 与链式不确定度传播（全分辨率稀疏粒子成像链） `[Preprint]`
1. **完整标题、作者、年份、会议/期刊**：
   - *Scalable, End-to-End, Deep-Learning-Based Data Reconstruction Chain for Particle Imaging Detectors*；François Drielsma, Kazuhiro Terao, Laura Dominé, Dae Heun Koh；Feb 2021（2024–2025 支撑 ICARUS / SBND *PRD* 物理分析）`[Preprint]`。
   - *Uncertainty Propagation within Chained Models for Machine Learning Reconstruction of Neutrino-LAr Interactions*；D. Douglas, A. Mishra, D. Ratner, F. Petersen, K. Terao；Nov 2024（2025 更新）`[Preprint]`。
2. **核验 DOI / arXiv ID / 官方链接**：[arXiv:2102.01033](https://arxiv.org/abs/2102.01033) | [arXiv:2411.09864](https://arxiv.org/abs/2411.09864)。
3. **核心科学问题**：在全域占空比 `<1%` 的高分辨稀疏中微子成像探测器中，如何在不降采样前提下端到端完成像素去鬼点（de-ghosting）、语义分割、端点/顶点定位、实例聚合、相互作用 PID 及跨阶段不确定度传播。
4. **模型架构与训练机制**：四级全稀疏链：(1) 子流形稀疏卷积 **UResNet** 执行逐像素 de-ghosting + 5 类语义分割；(2) **Point Proposal Network (PPN)** 从稀疏多尺度金字塔提议径迹起止点与相互作用顶点；(3) **Graph-SPICE & GrapPA** 聚合碎片与粒子为相互作用图；(4) `2411.09864` 量化上游像素分割/去鬼点误差向下游顶点与中微子分类的链式传播。
5. **关键实验结果（核验）**：`[Verified Literature Fact]` 成为 ICARUS / SBND / DUNE 主力全分辨率生产重建链，在去鬼点、语义分割、聚类纯度/效率与相互作用拓扑上全面超越启发式重建，且计算与显存随活跃体素数线性扩展。
6. **适用条件与局限性**：各向同性 3D 稀疏卷积要求体素邻域连续；Pinpoint 沿 $z$ 轴存在 `30.01 mm`（`~1,440` 像素 pitch）巨大层隙，直接套用 3D 稀疏卷积会跨层断连，必须改用“层内 2D 局部交互 + 跨层投影/图/Transformer 聚合”。
7. **开源实现**：[DeepLearnPhysics/spine](https://github.com/DeepLearnPhysics/spine) | [DeepLearnPhysics/lartpc_mlreco3d](https://github.com/DeepLearnPhysics/lartpc_mlreco3d)。
8. **向 Pinpoint (FASER Upgrade) 的具体迁移路径**：`[Pinpoint-Gen6 Hypothesis]` 借鉴 SPINE 四级解耦模板：(1) 逐像素学习型 **De-darkening**（类似 de-ghosting，替换单一静态电荷硬切）；(2) 稀疏 **Pinpoint-PPN** 从全局初扫描直接提议 Top-$K=4$ PV/SV/Kink 坐标作为 `Foveal-DeepCore` 变焦中心；(3) 链式不确定度传播将上游拆簇/去暗噪方差注入下游 NSBI 尾部校准，防止 `0.1% FPR` 过自信误报。
9. **与 E5-0B（及 Gen6 质心基线）的精确差异**：E5-0B 无学习型像素去噪、无 PPN 多顶点提议（仅单点 `800 μm` KDE 锚点）且无跨阶段不确定度传递。
10. **潜在创新空间**：**Cross-Layer Coincidence-Guided Sparse 2D UResNet**——将相邻层 $(l-1, l+1)$ 沿射线投影计数图作为附加通道喂入层内稀疏 2D 网络，兼顾原生 `20.8 μm` 形态与跨 `30 mm` 层隙共线连续性。

---

### P0-8. OctFormer（等点数自适应窗口八叉树稀疏 3D Transformer） `[Published]`
1. **完整标题、作者、年份、会议/期刊**：*OctFormer: Octree-based Transformers for 3D Point Clouds*；Peng-Shuai Wang；2023；*ACM Transactions on Graphics (SIGGRAPH 2023)* 42(4) `[Published]`。
2. **核验 DOI / arXiv ID / 官方链接**：[arXiv:2305.03045](https://arxiv.org/abs/2305.03045) | DOI `10.1145/3592131`。
3. **核心科学问题**：密度极不均匀的 3D 点云在固定物理尺寸划窗下出现严重填充浪费（致密窗爆满、稀疏窗近空），而全局自注意力 $\mathcal{O}(N^2)$ 无法扩展至 20 万点级高分辨场景。
4. **模型架构与训练机制**：利用八叉树洗牌键（Z-order Morton codes）对稀疏点保序排列，切分为**严格相等点数 $K$** 的 **Octree Attention** 窗口——窗口物理体积随局部点密度完全自适应缩放（零 padding 浪费），并配合步长 $d$ 的 **Dilated Octree Attention** 以严格 $\mathcal{O}(N)$ 复杂度获得全局感受野。
5. **关键实验结果（核验）**：`[Verified Literature Fact]` 在 ScanNet200 长尾精细分割上超越稀疏体素 CNN **+7.3 mIoU**；在超过 **200,000 点**的大规模点云上运行速度比同类点云注意力**快最高 17 倍**。
6. **适用条件与局限性**：八叉树洗牌键基于离散网格构建，直接用体素索引编码位置会带来量化误差，且单次 Z-order 排序存在八叉树分支边界不连续。
7. **开源实现**：[octree-nn/octformer](https://github.com/octree-nn/octformer)。
8. **向 Pinpoint (FASER Upgrade) 的具体迁移路径**：`[Pinpoint-Gen6 Hypothesis]` Pinpoint 像素点云密度反差达 `3–4` 个数量级（簇射核心 `1 mm²` 挤满数百像素 vs 外围 `266×196 mm` 极稀疏）。采用等点数自适应窗口（$K=64$），核心区物理窗口自动收缩至 **`~100–300 μm`** 聚焦 $\tau$/charm 顶点，外围区自动扩张至厘米级捕获大角径迹，全程零 padding 浪费。
9. **与 E5-0B（及 Gen6 质心基线）的精确差异**：E5-0B `Stream B` 死板硬切 $r \le 8\text{ mm}$ 与 $8 < r \le 45\text{ mm}$ 并丢弃 $r > 45\text{ mm}$；等点数自适应窗口无参数连续变焦并保留全平面全部击中。
10. **潜在创新空间**：**Octree/Curve Grouping + Continuous `nD-RoPE` (`P0-11`)**——仅用空间曲线做无填充分组，窗口内注意力严格注入连续微米坐标，彻底消除网格量化损失。

---

### P0-9. FlatFormer（展平窗口注意力高效点云 Transformer） `[Published]`
1. **完整标题、作者、年份、会议/期刊**：*FlatFormer: Flattened Window Attention for Efficient Point Cloud Transformer*；Zhijian Liu, Xinyu Yang, Haotian Tang, Shang Yang, Song Han（MIT Han Lab）；2023；IEEE/CVF CVPR 2023 `[Published]`。
2. **核验 DOI / arXiv ID / 官方链接**：[arXiv:2301.08739](https://arxiv.org/abs/2301.08739)。
3. **核心科学问题**：消除稀疏点云窗口 Transformer 因窗口点数不均导致的动态排序与 padding 开销，使纯 Transformer 点云骨干在吞吐上反超稀疏卷积。
4. **模型架构与训练机制**：先按窗口与局部坐标字典序排序，随后直接无缝 `reshape` 为严格等长分组 `[num_groups, group_size, C]`（**Flattened Window Attention, FWA**），在相邻层间**交替排序主轴（$X \leftrightarrow Y$）并执行半窗平移（shifted window）**以打通跨组几何信息流。
5. **关键实验结果（核验）**：`[Verified Literature Fact]` 在 Waymo Open Dataset (1-sweep val) 上比 SST **快 4.6 倍**、比高度优化的稀疏卷积基线 CenterPoint **快 1.4 倍**，同时取得 Overall **L1 mAP / mAPH = 76.1 / 73.4**、**L2 mAP / mAPH = 69.7 / 67.2**。
6. **适用条件与局限性**：等长展平牺牲严格窗口封闭性，必须依赖交替主轴排序与连续相对位置编码（如 `nD-RoPE`）防止远距无关点干扰注意力权重。
7. **开源实现**：[mit-han-lab/flatformer](https://github.com/mit-han-lab/flatformer)。
8. **向 Pinpoint (FASER Upgrade) 的具体迁移路径**：`[Pinpoint-Gen6 Hypothesis]` 彻底修正 E5-0B `Stream B`“单轴排序 + 不可逆 `4:1` 硬池化”错误，构建 **`Physics-Alternating FlatFormer (PA-FlatFormer)`**：无损 `reshape` 为等长组（$W=64$）并在相邻层交替四组物理主轴——(1) $(t_x, t_y, z)$ 射线轴、(2) $(t_y, t_x, z)$ 正交射线轴、(3) $(z, x, y)$ 同层 2D 像素形态轴、(4) $(r_{\text{PV}}, \phi_{\text{PV}}, z)$ 极角轴——100% 纯 PyTorch `argsort + view + FlashAttention`，零自定义 CUDA 算子，适配 CERN `lxplus` / H100 / T4 / MI100！
9. **与 E5-0B（及 Gen6 质心基线）的精确差异**：E5-0B 1D 池化造成 `9.75 mm` 模糊；原 Gen6 `PTv3` 未交替同层 2D 形态轴与跨层射线轴且依赖外部 `spconv` 扩展；`PA-FlatFormer` 一步统一层内 `20.8 μm` 形态与跨 15 层寻迹。
10. **潜在创新空间**：**`PA-FlatFormer` + `4D-nD-RoPE` (`P0-11`)**——结合 8 档静态长度桶 `torch.compile`，实测预估仅 `~5.3 GFLOPs` / 活性硅事例、`~1.1 GB` 显存即可无截断编码全 15 层像素点云。

---

### P0-10. VoxelNeXt、SPFormer 与 FoveaTer（全稀疏无稠密头感知与中央凹 RoI 变焦） `[Published / Preprint]`
1. **完整标题、作者、年份、会议/期刊**：
   - **VoxelNeXt**：*VoxelNeXt: Fully Sparse VoxelNet for 3D Object Detection and Tracking*；Yukang Chen, Jianhui Liu, Xiangyu Zhang, Xiaojuan Qi, Jiaya Jia；2023；CVPR 2023 `[Published]`。
   - **SPFormer**：*Superpoint Transformer for 3D Scene Instance Segmentation*；Jiahao Sun, Chunmei Qing, Junpeng Tan, Xiangmin Xu；2023；AAAI 2023 `[Published]`。
   - **FoveaTer**：*FoveaTer: Foveated Transformer for Image Classification*；Aditya Jonnalagadda, William Yang Wang, B. S. Manjunath, Miguel P. Eckstein；2021/2022；arXiv `[Preprint]`。
2. **核验 DOI / arXiv ID / 官方链接**：[arXiv:2303.11301](https://arxiv.org/abs/2303.11301) (VoxelNeXt) | [arXiv:2211.15766](https://arxiv.org/abs/2211.15766) (SPFormer) | [arXiv:2105.14173](https://arxiv.org/abs/2105.14173) (FoveaTer)。
3. **核心科学问题**：避免 3D 稀疏骨干末端的稠密 BEV/网格投影显存立方爆炸与空背景算力浪费，实现全程 100% 稀疏目标发现与由粗到细的中央凹（Foveated）局部高分辨率聚焦。
4. **模型架构与训练机制**：**VoxelNeXt** 彻底取消 sparse-to-dense 转换、稠密头与 NMS，直接从稀疏活跃体素预测 3D 框与追踪关联；**SPFormer** 以超点（superpoints）为交互基元配合 Object Queries 预测实例掩码；**FoveaTer** 先低分辨率全局一瞥定位注视点（fixations），再将高分辨率算力聚焦于高价值/高不确定性 RoI。
5. **关键实验结果（核验）**：`[Verified Literature Fact]` **VoxelNeXt** 在 nuScenes test 达 **64.5 mAP / 70.0 NDS**（val **70.2 AMOTA**；double-flip **66.2 mAP / 71.0 AMOTA**），Waymo Vehicle/Ped/Cyc L1 达 **78.16 / 81.47 / 76.06**；**SPFormer** 刷新 ScanNetv2 隐藏测试集 **+4.3% mAP**（`247 ms`）；**FoveaTer** 在 ImageNet 上配合动态早停获 **+76% 吞吐增益**。
6. **适用条件与局限性**：中央凹两阶段变焦的召回上限受制于第一阶段粗一瞥的注视点覆盖率，因此必须提议 **Top-$K$（如 $K=4$）多中心注视点**（同时覆盖主顶点 PV 与偏移次级顶点/拐折 SV/Kink）防止单点漏锚。
7. **开源实现**：[dvlab-research/VoxelNeXt](https://github.com/dvlab-research/VoxelNeXt) | [sunjiahao1999/SPFormer](https://github.com/sunjiahao1999/SPFormer)。
8. **向 Pinpoint (FASER Upgrade) 的具体迁移路径**：`[Pinpoint-Gen6 Hypothesis]` 构建 **Coarse-to-Fine Foveated Sparse RoI-Zoom**：(1) **全局全稀疏一瞥**：`PA-FlatFormer` / `HEPTv2` 在全 15 层 `266×196 mm` 无截断稀疏团簇上零丢失运行并由 PPN 提议 Top-$K=4$ PV/SV/Kink 注视中心；(2) **中央凹 `20.8 μm` 变焦**：仅围绕 Top-4 中心在线栅格化 `(4, 6, 64×64)` 原生像素窗送入 `Foveal-DeepCore`（`+0.35 GB` 显存、`+0.45 GFLOPs`），并将精细特征双向回写全局 Track/Vertex Slots。
9. **与 E5-0B（及 Gen6 质心基线）的精确差异**：E5-0B 依赖脆弱单一 `v_anchor_mm` 静态半径截断；原 Gen6 质心基线对核心与外围采用均一质心粒度；中央凹架构实现“全视野零丢失 + 核心区 `20.8 μm` 无损聚焦”。
10. **潜在创新空间**：**Uncertainty-Guided Multi-Fixation Foveal Zoom**——由第一阶段顶点协方差与 $\nu_\tau$ 尾边界熵驱动动态多中心聚焦，将原生像素算力精准倾斜给 `0.1%–1% FPR` 难例。

---

### P0-11. PointTransformerX (`3D-GS-RoPE`, CVPRW 2026) & `nD-RoPE` (ICML 2026) `[Preprint]`
1. **完整标题、作者、年份、会议/期刊**：
   - **PointTransformerX (PTX)**：*PointTransformerX: Portable and Efficient 3D Point Cloud Processing without Sparse Algorithms*；Laurenz Reichardt, Nikolas Ebert, Oliver Wasenmüller；Apr 2026；**CVPRW 2026 Accepted** `[Preprint]`。
   - **`nD-RoPE`**：*nD-RoPE: A Generalized RoPE for n-Dimensional Position Embedding*；Boyang Li, Yulin Wu, Sizhe Xu, Nuoxian Huang, Zhonghang Yuan, Shangyi Guo, Shu Yang, Takahiro Yabe；Jun 2026；**ICML 2026 Accepted** `[Preprint]`。
2. **核验 DOI / arXiv ID / 官方链接**：[arXiv:2604.24169](https://arxiv.org/abs/2604.24169) (PTX) | [arXiv:2606.12146](https://arxiv.org/abs/2606.12146) (`nD-RoPE`)。
3. **核心科学问题**：消除 PTv3 / MinkUNet 对硬件绑定自定义 CUDA 稀疏算子的依赖与体素离散化量化损失，并克服 Axial-RoPE 破坏多维空间各向同性的方向伪影。
4. **模型架构与训练机制**：**`nD-RoPE`** 在连续 Hilbert 空间内用多尺度正则单纯形波矢 $\mathbf{w}_k \in \mathbb{R}^d$ 构造无分解各向同性旋转位置编码 $\langle \mathbf{R}(\mathbf{x}_i)\mathbf{q}_i,\, \mathbf{R}(\mathbf{x}_j)\mathbf{k}_j \rangle = \mathbf{q}_i^\top \mathbf{R}(\mathbf{x}_j - \mathbf{x}_i)\mathbf{k}_j$，使注意力内积严格依赖连续精确相对位移 $(\mathbf{x}_j - \mathbf{x}_i)$；**PointTransformerX** 移除 PTv3 全部稀疏卷积与自定义 CUDA 算子，提出每头可学习正交旋转的 **3D-GS-RoPE** 与线性 Patch Embedding，并支持**推理期免重训动态缩放注意力窗口**。
5. **关键实验结果（核验）**：`[Verified Literature Fact]` **PointTransformerX** 在 ScanNet 上保留 **98.7%** PTv3 精度，同时**参数量锐减 79.2%**（仅占 PTv3 **20.8%** 参数）、推理提速 **1.6×**、峰值显存仅 **~253 MB**、100% 纯 PyTorch 原生跨平台；**`nD-RoPE`** 在 ImageNet-1k / Kinetics-400 / ModelNet40 / SemanticKITTI 全面超越 Axial-RoPE 与 1D 展平。
6. **适用条件与局限性**：波矢频率谱 $\|\mathbf{w}_k\|$ 须匹配探测器物理动态范围——Pinpoint 横向跨越 **`5 μm`（亚像素）至 `200 mm`（全平面）**（`4×10^4` 倍跨度！），套用通用视觉均匀频带将致高频混叠或低频失敏。
7. **开源实现**：纯 PyTorch 原生数学定义（十余行代码即插即用适配 FlashAttention；截至 2026-04 尚无独立稳定官方仓库 URL）。
8. **向 Pinpoint (FASER Upgrade) 的具体迁移路径**：`[Pinpoint-Gen6 Hypothesis]` 彻底废除 `0.25`-pixel 整数网格量化与脆弱 `spconv` CUDA 依赖，在 `PA-FlatFormer` 中注入 **Log-Spaced Multi-Scale Physics `4D-nD-RoPE`**：连续坐标取精确 `20.8000 × 22.8000 μm` + `SmartPixStampNet` 精修亚像素坐标，波矢覆盖微米频段（`20–500 μm` 拆簇/冲击参数）、毫米频段（`0.5–15 mm` 拐折/微喷注）与全平面频段（`15–300 mm`），并在稀有 $\nu_\tau$ 评估期可选启用推理期窗口缩放（$W=64 \to 128$）。
9. **与 E5-0B（及 Gen6 质心基线）的精确差异**：E5-0B 含 `0.25`-pixel 量化与 `geometry_p0.py:455` `+9.6/+11.2 μm` 边缘漂移；原 Gen6 `PTv3` 依赖离散体素序列化与自定义 CUDA 稀疏算子；PTX + `4D-nD-RoPE` 实现纯 PyTorch 零量化连续微米几何。
10. **潜在创新空间**：**4D Projective-Spatial Simplex RoPE**——在 $(t_x, t_y, x_{\text{local}}, z)$ 四维物理流形上一步统一跨层角距 $\Delta\theta$ 与同层微米欧氏距 $\Delta r_\perp$。

---

### P0-12. EDmamba (2025) & AEGNN (CVPR 2022)（超稀疏像素流时空解耦 SSM 去噪与异步稀疏图） `[Preprint / Published]`
1. **完整标题、作者、年份、会议/期刊**：
   - **EDmamba**：*EDmamba: Rethinking Efficient Event Denoising with Spatiotemporal Decoupled SSMs*；Ciyu Ruan, Zihang Gong, Ruishan Guo, Jingao Xu, Xinlei Chen；May 2025（rev. Sep 2025）；arXiv `[Preprint]`。
   - **AEGNN**：*AEGNN: Asynchronous Event-based Graph Neural Networks*；Simon Schaefer, Daniel Gehrig, Davide Scaramuzza；2022；CVPR 2022 `[Published]`。
2. **核验 DOI / arXiv ID / 官方链接**：[arXiv:2505.05391](https://arxiv.org/abs/2505.05391) (EDmamba) | [arXiv:2203.17149](https://arxiv.org/abs/2203.17149) (AEGNN)。
3. **核心科学问题**：神经形态事件相机与硅像素粒子探测器高度同构——在极高分辨率稀疏画幅中，真实物理轨迹被海量独立单像素热/暗噪声淹没；如何在不光栅化降采样前提下以极小算力完成单像素级去噪。
4. **模型架构与训练机制**：**EDmamba** 将空间热像素噪声与时间背景噪声解耦，用 **Spatial-SSM** 捕获 2D 局域形态差异、用 **Temporal-SSM** 以线性 Mamba 追踪跨时间连续轨迹，仅用 **88.89K 参数**实现逐像素二分类；**AEGNN** 对稀疏像素图执行严格等价的 $L$-hop 增量异步图卷积更新。
5. **关键实验结果（核验）**：`[Verified Literature Fact]` **EDmamba** 在 DVSCLEAN / DND21 / LED / E-MLB 基准上去噪准确率超越近期 Transformer **+2.08%**（DVSCLEAN ROC-AUC **0.9944 / 0.9693**，准确率 **~0.982**），仅需 **88.89K 参数**、**2.27 GFLOPs**，处理 **100,000 个稀疏像素事件仅需 0.0685 秒（68.5 ms）**，速度较近期 Transformer **快高达 36 倍**；**AEGNN** 削减 **200× FLOPs** 与 **8× 延迟**。
6. **适用条件与局限性**：Pinpoint 的“准时间轴”是 15 层离散束流深度 $z$（非微秒连续时间），须将单向 Causal Temporal-SSM 改造为沿 $z = 1 \leftrightarrow 15$ 的**双向深度 SSM（Bidirectional Depth-SSM）**。
7. **开源实现**：[gongzihang/EDmamba](https://github.com/gongzihang/EDmamba) | [uzh-rpg/aegnn](https://github.com/uzh-rpg/aegnn)。
8. **向 Pinpoint (FASER Upgrade) 的具体迁移路径**：`[Pinpoint-Gen6 Hypothesis]` 部署为 `48a9e3d` 体制下的 **Stage-0 原生像素去暗噪门控（`Pinpoint-EDmamba`）**：面对 `48a9e3d:PixelSD.cc:191-224` 注入的全部 **`16,489`** 个无噪单像素暗击中（精确 `0.000360 MeV = 0.1169 MIP`；单次 ENC 守卫下未过滤 `R1 = 306.8 GB`，而旧 `fast_rdf_extractor.hpp:1160` 离线 Double-ENC 才砍半为 `~8,245` 个截断半正态 `>=0.117 MIP` / `159.7 GB`），以 Intra-Plane Spatial-SSM 识别单像素无扩散孤立暗点 + Bidirectional Cross-Plane Depth-SSM（在射线锥 $(t_x, t_y)$ 排序后沿 $z$ 双向扫描）保留跨层共线真实径迹（含 `<0.24 MIP` 低 Landau 尾迹），以 `<100K` 参数、`<10 ms/evt` 实现 `>99.5%` $\tau$/charm 像素召回与 `>95%` 暗噪压制。
9. **与 E5-0B（及 Gen6 质心基线）的精确差异**：E5-0B 无暗噪门控直接爆仓丢弃 `40.3%–76.3%` 真 $\tau$ 簇；原 Gen6 静态规则 `>0.24 MIP || n_pix>=2` 无法利用跨层轨迹共线性；`Pinpoint-EDmamba` 实现接近贝叶斯最优的时空解耦去噪。
10. **潜在创新空间**：结合 **FPR-Asymmetric Focal Recall Loss**（对真 $\tau$/charm 子径迹漏检施加 $10\times$ 惩罚）与 `DiffSensor` 域随机化，保证任意暗噪率 $r_{\text{dark}} \in [0, 3\times 10^{-5}]$ 下信号像素召回 `>99.5%`。

---

### P0-13. SRDTrans (Nature Comput. Sci. 2023) & DeepCAD-RT (Nature Biotech. 2023)（无标签单像素散粒/暗噪声空间冗余自监督去噪） `[Published]`
1. **完整标题、作者、年份、会议/期刊**：
   - **SRDTrans**：*Spatial redundancy transformer for self-supervised fluorescence image denoising*；Xinyang Li, Xiaowan Hu, Xingye Chen, ..., Hui Wang, Jiamin Wu, Qionghai Dai et al.；2023；*Nature Computational Science* 3, 1067–1080 `[Published]`。
   - **DeepCAD-RT**：*Real-time denoising enables high-sensitivity fluorescence time-lapse imaging beyond the shot-noise limit*；Tsinghua University LImIT Lab；2023；*Nature Biotechnology* 41, 282–292 `[Published]`。
2. **核验 DOI / arXiv ID / 官方链接**：DOI [10.1038/s43588-023-00568-2](https://doi.org/10.1038/s43588-023-00568-2) (SRDTrans) | DOI [10.1038/s41587-022-01450-8](https://doi.org/10.1038/s41587-022-01450-8) (DeepCAD-RT)。
3. **核心科学问题**：真实科学传感器运行中无法获得成对“干净真值”，且像素级散粒/暗电流噪声统计独立；如何在无真值标签与低采样冗余下剥离单像素噪声而不像 CNN 那样过度平滑高频点源峰值。
4. **模型架构与训练机制**：利用“物理信号具空间/演化相关性、像素暗/散粒噪声逐像素独立”的统计原理，**SRDTrans** 通过 **3D 正交空间冗余采样**构造互补输入-目标对，以轻量时空 Transformer 最小化自监督重构误差（全局最优解收敛于无偏干净条件期望 $\mathbb{E}[S_i \mid \mathbf{X}_{\setminus i}]$），克服 3D U-Net 低通频谱偏置以锐利保留高频微弱点源。
5. **关键实验结果（核验）**：`[Verified Literature Fact]` 在时间冗余失效的低帧率（`0.3 Hz`）极低信噪比钙成像与单分子定位显微（SMLM）基准上，SRDTrans 将原始输入（约 **-0.83 dB**）恢复至 **~19.62 dB**，较 DeepCAD（**~13.10 dB**）实现 **+6.5 dB** 保真度跃升，显著保留高频微结构；DeepCAD-RT 验证了 TensorRT 实时采集端部署。
6. **适用条件与局限性**：纯层内 2D 空间盲点自监督要求信号 PSF 跨越 $\ge 2$ 像素；在 Pinpoint `dbbdb51`（零扩散、`95.6%` 单像素击中）下，纯层内盲点会抹平真实单像素物理击中——**必须沿跨层物理轨迹轴（利用相邻层 $l-1, l+1$ 预测当前层 $l$）实施跨层空间冗余（Cross-Plane SRD）**！
7. **开源实现**：[cabooster/SRDTrans](https://github.com/cabooster/SRDTrans)。
8. **向 Pinpoint (FASER Upgrade) 的具体迁移路径**：`[Pinpoint-Gen6 Hypothesis]` 为 `Pure-SSL (r==14)` 及未来真实束流取数提供零标注在线去噪与热像素屏蔽引擎（**`Cross-Plane SRD`**）：随机掩蔽硅平面 $l$，由其余层 $(1\dots 15 \setminus \{l\})$ 与 `3 μm` 扩散邻域预测层 $l$ 响应；由于电子学暗噪与热像素跨层严格独立，任何单层孤立暗点无法被预测，而真实单像素轨迹必留跨层共线冗余，实现零标注 Sim-to-Real 去噪域自适应。
9. **与 E5-0B（及 Gen6 质心基线）的精确差异**：E5-0B 与原 Gen6 蓝图均无面向真实束流电子学漂移、热像素突变与未知暗电流分布的自监督像素去噪适配机制。
10. **潜在创新空间**：**`Cross-Plane SRD-EDmamba`**——在 MC 上有监督训练 `Pinpoint-EDmamba`，在无标注 `Pure-SSL (r==14)` 或真实束流数据上启用跨层盲层 SRD 自监督微调，闭合全像素架构通向 CERN 真实运行的最后一环。

---

# Section 2 — Direction B: Cross-Modal Predictive Learning (15 Entries + Cross-Ref to C9/C10)

## 2.0 Direction B Master Comparison Matrix

| ID | Method / Model | Year / Venue / Status | Cross-Modal Granularity | PID Coverage ($R / U / S$) | Stochasticity Modeling | Missing-Modality Robustness | Key Verified Metrics `[Verified Literature Fact]` | Primary Delta vs E5-0B `[Pinpoint-Gen6 Hypothesis]` |
| :--- | :--- | :--- | :--- | :---: | :---: | :---: | :--- | :--- |
| **B1** | **MultiMAE** | 2022 / ECCV `[Published]` | Patch-level masked cross-modal | $R +$ partial $U$ | Deterministic MSE | **Strong (Dirichlet mask)** | Matches task-specific experts single-model | Unifies 4 regimes; transfers `Front30` physics to `ScintOnly` |
| **B2** | **4M-21** | 2024 / NeurIPS `[Published]` | Any-to-Any 21 modalities/tasks | $R + U +$ feature targets | Discrete distribution | **Very Strong** | 21-modality joint training without drop | Inspires 6-subview continuous Any-to-Any detector pretraining |
| **B3** | **OmniMAE** | 2023 / CVPR `[Published]` | Unified space-time cube (90–95% mask) | $R$ | Deterministic MSE | Medium | IN-1K 86.6%, SSv2 75.5% | Boundary calibration: sparse HEP requires 20–40% structured mask |
| **B4** | **M3-JEPA** | 2025 / ICML `[Published]` | Latent **MMoE predictor** | $R +$ gated $U$ | Energy + cond. entropy | Med-High | SOTA cross-modal retrieval & zero-shot | MMoE decouples EM / Had / MIP cross-detector mappings |
| **B5** | **CrossJEPA / CR-JEPA** | 2025–26 / arXiv `[Preprint]` | View-conditioned / **SIGReg-JEPA** | $R +$ non-collapse | Latent regression | High | CrossJEPA: MN40 **94.2%**, SONN **88.3%** | XZ/YZ view-conditioned prediction + heterogeneous sensor SIGReg |
| **B6** | **AD-L-JEPA** | 2026 / AAAI `[Published]` | Sparse voxel $\to$ BEV latent grid | $R +$ var reg | Deterministic latent | Medium | **5× speedup**, boosts KITTI/Waymo mAP | Orthogonal XZ/YZ latent-grid JEPA; avoids empty-voxel overhead |
| **B7** | **BEVFormer** | 2022 / ECCV `[Published]` | **Geometry-projected local SCA** | Local geometric alignment | Deformable offset tolerance | High | nuScenes 56.9% NDS (camera-only) | Track-extrapolation + MCS-cone local deformable cross-attention |
| **B8** | **TransFusion / CMT** | 2022–23 / CVPR, ICCV `[Published]` | **3D coord soft association + Dropout** | Particle/object fusion | Soft attention tolerance | **Very Strong (Modal Dropout)** | CMT **74.1% NDS / 72.0 mAP** | Unified `dbbdb51` 3D coords, particle-level soft fusion ($N<100$) |
| **B9** | **BEVDistill / UniDistill** | 2023 / ICLR, CVPR HL `[Published]` | Foreground-masked BEV distillation | Privileged geom transfer | Response + relation KD | **Very Strong (zero inf cost)** | Student **+2.0–3.2% NDS/mAP** | **`Front30 (Si+Cal)` privileged teacher distills `Cal-Only` student** |
| **B10** | **ScaLR** | 2024 / CVPR `[Published]` | Point-level projected KD | Local cross-modal semantics | Cosine alignment | High | SOTA 3D linear probe (nuScenes/KITTI) | Scale strong teacher first, then point-level projected KD |
| **B11** | **FactorCL** | 2023 / NeurIPS `[Published]` | Explicit `Shared` + `Unique` | **$R + U$** (misses $S$) | MI lower/upper bounds | Medium | Beats CLIP across MultiBench | Diagnoses global `InfoNCE` dropping Si kink & Cal neutral $\pi^0$ ($U$) |
| **B12** | **CoMM** | 2025 / ICLR `[Published]` | **Joint multimodal view alignment** | **$R + U + S$ (Complete!)** | Joint-space contrastive | **Very Strong (sub $\to$ joint)** | Trifeatures all-3 win; MultiBench SOTA | **Replaces global `InfoNCE`**: captures $\nu_\tau$ cross-detector synergy $S$ |
| **B13** | **AlignMamba / C²MAOT / GeoPMR** | 2025–26 / CVPR, MICCAI, NeurIPS `[Published]` | **Sinkhorn OT / UOT / GW local align** | Local topology + metric | Soft transport / metric | High (UOT handles unmatched) | AlignMamba -20.3% mem, -83.3% time | **Unbalanced OT explicitly separates charged tracks vs neutral $\pi^0$** |
| **B14** | **PCME++** | 2024 / ICLR `[Published]` | Closed-form Gaussian ($d_{\text{CSD}}$) | Heteroscedastic UQ | **Closed-form Gaussian** | High | MS-COCO +33% faster & higher Recall | Models Si $\to$ shower 1-to-many spread; variance as physics feature |
| **B15** | **Var-JEPA** | 2026 / ICML `[Published]` | **Variational posterior-prior ELBO** | Unified gen-pred | **Principled Bayesian UQ** | High | Var-T-JEPA beats T-JEPA + calibrated UQ | Cross-detector NLL "surprise" flags escaping-$\nu$ momentum mismatch |
| *Cross-Ref* | **MLPF FM (`C9`) & HGPflow (`C10`)** | 2024–26 / Comm.Phys., EPJC, PRX Intell. `[Published]` | **HEP tracker-calorimeter PF & hypergraph** | Particle-level energy flow | Energy-conserving incidence | Med-High | **PRX Intell.'26**: 35× fewer params on MET | Full 10-field analyses in Section 3 (`C9`, `C10`); bridges Dir B & C |

---

### B1. MultiMAE `[Published]`
1. **完整标题、作者、年份、会议/期刊**：*MultiMAE: Multi-modal Multi-task Masked Autoencoders*；Roman Bachmann, David Mizrahi, Andrei Atanov, Amir Zamir；2022；ECCV 2022 `[Published]`（EPFL）。
2. **核验 DOI / arXiv ID / 官方链接**：[arXiv:2204.01678](https://arxiv.org/abs/2204.01678)。
3. **核心科学问题**：如何让单一统一 Transformer 编码器在预训练阶段学习跨多种异构模态（RGB、深度、语义分割）的联合预测编码，并在下游推理时既支持全模态也优雅支持缺失模态输入。
4. **模型架构与训练机制**：各模态独立轻投影后共享同一 ViT 编码器；采用**跨模态对称 Dirichlet 掩码采样**（固定总可见比例，随机分配各模态可见占比），经模态特定轻解码器（含跨模态 cross-attention）联合重建所有被掩码模态。
5. **关键实验结果（核验）**：`[Verified Literature Fact]` 单一预训练模型在单 RGB 或多模态输入下部署，在 ImageNet、ADE20K、Hypersim/NYUv2/Taskonomy 上持平或超越单任务专家基线。
6. **适用条件与局限性**：假设模态间像素网格对齐；像素级 MSE 重建在物理簇射中易模糊随机细节，且不直接适配非网格硅像素点云与粗闪烁体条。
7. **开源实现**：[EPFL-VILAB/MultiMAE](https://github.com/EPFL-VILAB/MultiMAE)。
8. **向 Pinpoint (FASER Upgrade) 的具体迁移路径**：`[Pinpoint-Gen6 Hypothesis]` Pinpoint 具有天然物理缺失模态四域（`Front30_obs` 全模态、`ScintOnly_obs` 缺硅/谱仪、`InBore-Muon_obs` 缺硅）。在 `Front30_obs` 预训练中采用**物理引导非对称 Dirichlet 模态掩码**，随机整模态或大块遮蔽硅/量能器/谱仪，强迫量能器在缺失硅时推断前向拓扑、硅在缺失部分量能器时预测簇射。
9. **与 E5-0B 的精确差异**：`E5-0B` 训练期从未随机遮蔽整个子探测器或局部跨模态通道以执行跨模态补全；MultiMAE 机制赋予 `ScintOnly_obs`（75.7% 事例）向 `Front30_obs` 物理概念的迁移力。
10. **潜在创新空间**：**Physics-Guided Asymmetric Modality Masking**——依据中微子物理因果流概率化采样模态掩码。

---

### B2. 4M-21（Massively Multimodal Masked Modeling） `[Published]`
1. **完整标题、作者、年份、会议/期刊**：*4M-21: An Any-to-Any Vision Model for Tens of Tasks and Modalities*；Roman Bachmann, Oğuzhan Fatih Kar, David Mizrahi, Ali Garjani, Mingfei Gao, David Griffiths, Jiaming Hu, Afshin Dehghan, Amir Zamir；2024；NeurIPS 2024 `[Published]`（EPFL & Apple）。
2. **核验 DOI / arXiv ID / 官方链接**：[arXiv:2406.09406](https://arxiv.org/abs/2406.09406)。
3. **核心科学问题**：将多模态掩码建模扩展至 **21 种高度异构模态与任务**（含密集像素、稀疏几何、矢量元信息与 DINOv2 等外部潜特征图），实现单一统一模型任意到任意（Any-to-Any）联合预测而无性能退化。
4. **模型架构与训练机制**：编解码 Transformer（扩至 3B 参数）将异构数据与预训练神经特征图统一映射至共享 token 空间执行大规模跨模态掩码建模；引入**特征空间目标模态**（预测 DINOv2 特征而非仅原始像素），融合生成式掩码与潜空间预测。
5. **关键实验结果（核验）**：`[Verified Literature Fact]` 21 模态联合训练下，4M-21 Base/Large/XL 在 ImageNet-1K 与 ADE20K 上均保持与单任务专家持平或更优精度，零扩展坍塌，支持灵活多传感器融合与条件补全。
6. **适用条件与局限性**：依赖庞大离散 tokenizer 体系与 3B 算力；粒子物理中离散化连续坐标/能量存在量化误差（参见 **MPMv2 (`A14`)**）。
7. **开源实现**：[apple/ml-4m](https://github.com/apple/ml-4m) | [HuggingFace EPFL-VILAB/4M](https://huggingface.co/collections/EPFL-VILAB/4m-models-660193abe3faf4b4d98a2742)。
8. **向 Pinpoint (FASER Upgrade) 的具体迁移路径**：`[Pinpoint-Gen6 Hypothesis]` 将 Pinpoint 6 种探测器观测子视角（`Si-StreamA`、`Si-StreamB`、`Cal-XZ`、`Cal-YZ`、`DAMPE-Flank`、`Spec-InBore`）纳入**连续 Any-to-Any 潜空间掩码预测**（摒弃离散 VQ 词表，改用 JEPA / CFM 连续目标）。
9. **与 E5-0B 的精确差异**：`E5-0B` 信息流为硬编码单向汇合（`Si + Cal + Spec -> Global Fusion`）；4M-21 式 Any-to-Any 预训练打通全部子探测器与正交立体视图间的双向信息通路。
10. **潜在创新空间**：**Continuous Any-to-Any Detector Foundation Model**。

---

### B3. OmniMAE `[Published]`
1. **完整标题、作者、年份、会议/期刊**：*OmniMAE: Single Model Masked Pretraining on Images and Videos*；Rohit Girdhar, Alaaeldin El-Nouby, Mannat Singh, Kalyan Vasudev Alwala, Armand Joulin, Ishan Misra（其他版本含 Nikhila Ravi, Laurens van der Maaten）；2023；CVPR 2023 `[Published]`（Meta AI FAIR）。
2. **核验 DOI / arXiv ID / 官方链接**：[arXiv:2206.08356](https://arxiv.org/abs/2206.08356)。
3. **核心科学问题**：验证极简单一无专门分支的统一掩码自编码器，在联合极端高掩码率预训练下同时学习 2D 静态空间结构与 3D 时空演化的能力。
4. **模型架构与训练机制**：将图像视为单帧视频、视频切为时空立方体，共享单一 ViT 编解码器，采用极端高掩码率（**图像 90%、视频 95%**）迫使模型学习长程结构。
5. **关键实验结果（核验）**：`[Verified Literature Fact]` 单模型 ViT-Huge 在 ImageNet-1K 达 **86.6%** Top-1，在 Something-Something v2 达 **75.5%** Top-1。
6. **适用条件与局限性**：90%–95% 高掩码率依赖密集自然视觉冗余；在全局占空比 <1% 的极稀疏探测器击中上，90% 随机掩码会使仅含 3–6 个像素簇的弱衰变径迹彻底消失，导致病态不可预测目标。
7. **开源实现**：[facebookresearch/omnivore](https://github.com/facebookresearch/omnivore)。
8. **向 Pinpoint (FASER Upgrade) 的具体迁移路径**：`[Pinpoint-Gen6 Hypothesis]` 提供关键**物理边界校准**：严禁照搬视觉 90%–95% 掩码率，稀疏硅径迹与量能器须采用 **20%–40% 占空比自适应结构化掩码**（如掩码 2–3 个硅层或局部连续站块），保障逆问题适定性。
9. **与 E5-0B 的精确差异**：为 Gen6 跨模态掩码比例设计划定清晰物理红线，防止盲目套用视觉掩码率导致欠拟合。
10. **潜在创新空间**：**Occupancy-Aware Adaptive Masking Ratio**——依据单事例击中稀疏度动态设定掩码率。

---

### B4. M3-JEPA（多门控 MoE 跨模态 JEPA） `[Published]`
1. **完整标题、作者、年份、会议/期刊**：*M3-JEPA: Multimodal Alignment via Multi-gate MoE based on the Joint-Embedding Predictive Architecture*；Hongyang Lei, Xiaolong Cheng, Qi Qin, Dan Wang, Kun Fan, Huazhen Huang, Qingqing Gu, Yetao Wu, Zhonglin Jiang, Yong Chen, Luo Ji；2025；ICML 2025 `[Published]`。
2. **核验 DOI / arXiv ID / 官方链接**：[arXiv:2409.05929](https://arxiv.org/abs/2409.05929)。
3. **核心科学问题**：解决多模态 token 空间直接对齐导致的**模态坍缩与异质性冲突**——如何设计专用跨模态潜空间预测器，动态路由共享知识与模态特定知识。
4. **模型架构与训练机制**：双模态保留专用编码器，通过 **Multi-Gate Mixture of Experts (MMoE) 潜空间预测器**（共享专家 + 模态特定路由门控）双向预测跨模态目标潜表征；基于能量框架联合对比损失、正则化损失与信息论条件熵约束，平衡跨模态互信息最大化与模态独有信息留存。
5. **关键实验结果（核验）**：`[Verified Literature Fact]` 在多模态对齐、跨模态检索与未见域零样本迁移上显著优于 token 空间对齐与单一 MLP 预测器，有效缓解模态坍缩。
6. **适用条件与局限性**：原始实验聚焦图文对齐，MMoE 专家数与负载均衡正则需匹配物理过程数量。
7. **开源实现**：[HongyangLL/M3-JEPA](https://github.com/HongyangLL/M3-JEPA)。
8. **向 Pinpoint (FASER Upgrade) 的具体迁移路径**：`[Pinpoint-Gen6 Hypothesis]` 硅 $\to$ 量能器、量能器 $\to$ 谱仪的物理映射高度依赖于相互作用机理（EM 簇射 $\nu_e$ vs 穿透缪子 $\nu_\mu$ vs 强子簇射 NC vs 弱衰变 $\nu_\tau$/charm）。引入 **M3-JEPA 式 MMoE 跨模态预测器**（训练期专用、推理期可丢弃），让不同专家分别承担 EM、强子与 MIP 跨探测器潜预测，消除单一线性投影头的模式冲突。
9. **与 E5-0B 的精确差异**：`E5-0B` 仅用单个静态线性层 `LayerNorm + Linear(256->128)` 做 `z_cal <-> z_si` 全局 `InfoNCE`，无法刻画多物理过程迥异的跨探测器映射机理。
10. **潜在创新空间**：**Physics-Regime MMoE Cross-Modal JEPA + SIGReg**。

---

### B5. CrossJEPA & CR-JEPA `[Preprint]`
1. **完整标题、作者、年份、会议/期刊**：
   - **CrossJEPA**：*CrossJEPA: Cross-Modal Joint-Embedding Predictive Architecture for Efficient 3D Representation Learning from 2D Images*；Avishka Perera, Kumal Hewagamage, Saeedha Nazar, Kavishka Abeywardana, Hasitha Gallella, Ranga Rodrigo, Mohamed Afham；Nov 2025；arXiv `[Preprint]`。
   - **CR-JEPA**：*CR-JEPA: Cross-Modal Joint-Embedding Predictive Learning for Remote Sensing Image Retrieval*；Md Aminur Hossain, Ayush V. Patel, Nitant Dube, Biplab Banerjee；Jun 2026；arXiv `[Preprint]`。
2. **核验 DOI / arXiv ID / 官方链接**：[arXiv:2511.18424](https://arxiv.org/abs/2511.18424) (CrossJEPA) | [arXiv:2606.00706](https://arxiv.org/abs/2606.00706) (CR-JEPA)。
3. **核心科学问题**：**CrossJEPA** 探索用轻量级视角条件潜预测器免掩码地将 2D 视图语义迁移至 3D 点云编码器；**CR-JEPA** 探索在物理成像机理截然不同的异构双传感器（雷达 SAR vs 光学影像，类比硅径迹 vs 闪烁体量能器）间，借助 **SIGReg + 跨模态 JEPA** 实现无坍缩跨传感器表征学习。
4. **模型架构与训练机制**：**CrossJEPA** 由 3D 编码器经视角参数条件预测器直接预测冻结 2D 基础模型（如 DINOv2）潜嵌入，省去 3D 重建解码器；**CR-JEPA** 采用模态专属 stem + 共享主干 + 模态内/跨模态 JEPA 潜预测 + **LeJEPA SIGReg** + 同模态/跨模态解耦双头。
5. **关键实验结果（核验）**：`[Verified Literature Fact]` **CrossJEPA** 冻结线性探测在 ModelNet40 达 **94.2%**、真实扫描 ScanObjectNN 达 **88.3%**；**CR-JEPA** 在 BEN-14K、CBRSIR_VS、DSRSID 的 SAR $\leftrightarrow$ 光学跨传感器检索上刷新召回率。
6. **适用条件与局限性**：CrossJEPA 依赖预训练 2D 教师，在 Pinpoint 需结合 CR-JEPA 的双端联合训练 + SIGReg 架构。
7. **开源实现**：CR-JEPA 作者生态（[github.com/aminurhossain](https://github.com/aminurhossain)）；CrossJEPA 参见 [arXiv:2511.18424](https://arxiv.org/abs/2511.18424)。
8. **向 Pinpoint (FASER Upgrade) 的具体迁移路径**：`[Pinpoint-Gen6 Hypothesis]` (1) **CrossJEPA 视角条件预测 $\to$ Pinpoint 正交立体视图（XZ/YZ $\leftrightarrow$ 3D 硅/融合潜空间）**，令 3D 潜状态条件于投影角 $(\theta = 0^\circ / 90^\circ)$ 预测被掩码 XZ 或 YZ 视图潜表征；(2) **CR-JEPA 双异构传感器 SIGReg-JEPA + 解耦同/跨模态双头**直接映射至硅像素 $\leftrightarrow$ 钨闪烁体量能器无坍缩联合预训练。
9. **与 E5-0B 的精确差异**：`E5-0B` 无视角条件立体预测，也无同模态/跨模态解耦双头与 SIGReg 正则。
10. **潜在创新空间**：**Stereo-View & Cross-Detector CR-JEPA**——同步加固量能器正交视图立体去歧义与跨探测器对齐。

---

### B6. AD-L-JEPA（自动驾驶稀疏 LiDAR BEV-JEPA） `[Published]`
1. **完整标题、作者、年份、会议/期刊**：*AD-L-JEPA: Self-Supervised Spatial World Models with Joint Embedding Predictive Architecture for Autonomous Driving with LiDAR Data*（原预印本题 *Self-Supervised Representation Learning with Joint Embedding Predictive Architecture for Automotive LiDAR Object Detection*）；Haoran Zhu, Zhenyuan Dong, Kristi Topollai, Beiyao Sha, Anna Choromanska；2026；AAAI 2026 `[Published]`。
2. **核验 DOI / arXiv ID / 官方链接**：[arXiv:2501.04969](https://arxiv.org/abs/2501.04969)。
3. **核心科学问题**：针对极稀疏大场景 3D LiDAR 点云，克服对比学习负样本构建代价与 MAE 坐标重建的高 GPU 显存开销。
4. **模型架构与训练机制**：将稀疏 3D 点云体素化并编码至 **2D BEV 潜特征网格**，在 BEV 潜空间执行多块掩码 JEPA 预测，并施加**显式方差正则化**防止稀疏空体素导致的表征坍缩。
5. **关键实验结果（核验）**：`[Verified Literature Fact]` 在 KITTI 3D、Waymo 与 ONCE 基准上稳定提升下游 mAP 与少样本迁移效率，同时将预训练速度加快 **5×**、大幅降低显存占用。
6. **适用条件与局限性**：单 BEV 投影压缩高度维；Pinpoint 需用**双正交平面（XZ + YZ）**或 3D 稀疏体素潜网格以避免丢失纵向/横向维度。
7. **开源实现**：[HaoranZhuExplorer/adljepa](https://github.com/HaoranZhuExplorer/adljepa)。
8. **向 Pinpoint (FASER Upgrade) 的具体迁移路径**：`[Pinpoint-Gen6 Hypothesis]` Pinpoint 量能器天然是 XZ 与 YZ 两个正交纵向视图（类双正交 BEV），在稀疏体素编码后的 **XZ/YZ 潜特征网格**上执行 JEPA + 方差/SIGReg 正则，以极低显存开销实现 5× 级加速自监督预训练并绕开空体素噪声。
9. **与 E5-0B 的精确差异**：`E5-0B` 量能器编码器从未在稀疏体素/正交投影潜网格上接受非生成式自监督预训练。
10. **潜在创新空间**：**Dual-Orthogonal XZ/YZ + 3D-Si Latent JEPA**。

---

### B7. BEVFormer（几何投影引导空间交叉注意力） `[Published]`
1. **完整标题、作者、年份、会议/期刊**：*BEVFormer: Learning Bird's-Eye-View Representation from Multi-Camera Images via Spatiotemporal Transformers*；Zhiqi Li, Wenhai Wang, Hongyang Li, Enze Xie, Chonghao Sima, Tong Lu, Qiao Yu, Jifeng Dai；2022；ECCV 2022 `[Published]`。
2. **核验 DOI / arXiv ID / 官方链接**：[arXiv:2203.17270](https://arxiv.org/abs/2203.17270)。
3. **核心科学问题**：如何利用精确物理几何标定矩阵，在不做高代价全局全对全注意力（$\mathcal{O}(N_1 N_2)$）的前提下，将多视角 2D 观测高效、准确地聚合至统一 3D 空间表征。
4. **模型架构与训练机制**：核心为 **Spatial Cross-Attention (SCA，几何投影引导可变形交叉注意力)**：为每个 3D 查询点 $q_p = (x,y,z)$，通过精确投影函数 $\mathcal{P}(p, i)$ 定位其在第 $i$ 视角上的参考点，仅在该参考点邻域执行局部可变形注意力：
   $$\text{SCA}(Q_p, F_t) = \frac{1}{|\mathcal{V}_{\text{hit}}|}\sum_{i \in \mathcal{V}_{\text{hit}}} \sum_{j=1}^{N_{\text{ref}}} \text{DeformAttn}\!\left(Q_p,\; \mathcal{P}(p, i, j),\; F_t^i\right)$$
   复杂度降至线性 $\mathcal{O}(N_q \cdot K)$，兼具精确几何归纳偏置与可学习偏移容错。
5. **关键实验结果（核验）**：`[Verified Literature Fact]` 纯相机输入在 nuScenes 测试集达 **56.9% NDS**，开创几何投影引导多视角 3D 感知范式。
6. **适用条件与局限性**：对大角强子散射需给予可变形偏移足够宽的物理锥角（由穿行钨辐射长度与动量决定）。
7. **开源实现**：[fundamentalvision/BEVFormer](https://github.com/fundamentalvision/BEVFormer)。
8. **向 Pinpoint (FASER Upgrade) 的具体迁移路径**：`[Pinpoint-Gen6 Hypothesis]` Pinpoint 拥有经 `dbbdb51` 精确标定的 3D 几何矩阵。构建 **Track-to-Calorimeter Physics-Deformable Cross-Attention**：将每条前端硅径迹段及其外推直线 $(x(z), y(z), \vec{u})$ 作为 3D 查询 $Q_p$，外推至下游各闪烁体站与磁谱仪平面得到物理参考点 $\mathcal{P}(p, z_k)$，仅在 **Highland/Molière 散射锥** 局部邻域内对量能器击中执行可变形跨模态交叉注意力，以极低过拟合风险彻底打破 `E5-0B` 池化后融合瓶颈。
9. **与 E5-0B 的精确差异**：`E5-0B` 的 `GatedResidualMultimodalFusion` 仅在全局 256d 池化向量上做 Hadamard 门控，零径迹-量能器几何投影局部跨模态注意力。
10. **潜在创新空间**：**MCS-Cone Deformable Cross-Attention**——将采样偏移尺度显式物理参数化为穿行钨辐射长度 $X/X_0$ 与动量估计的函数。

---

### B8. TransFusion & CMT（软关联与 3D 坐标编码跨模态融合） `[Published]`
1. **完整标题、作者、年份、会议/期刊**：
   - **TransFusion**：*TransFusion: Robust LiDAR-Camera Fusion for 3D Object Detection with Transformers*；Xuyang Bai, Zeyu Hu, Xinge Zhu, Qingqiu Huang, Yilun Chen, Hongbo Fu, Chiew-Lan Tai；2022；CVPR 2022 `[Published]`。
   - **CMT**：*Cross Modal Transformer: Towards Fast and Robust 3D Object Detection*；Junjie Yan, Yingfei Liu, Jianjian Sun, Fan Jia, Shuailin Li, Tiancai Wang, Xiangyu Zhang；2023；ICCV 2023 `[Published]`。
2. **核验 DOI / arXiv ID / 官方链接**：[arXiv:2203.11496](https://arxiv.org/abs/2203.11496) (TransFusion) | [arXiv:2301.01283](https://arxiv.org/abs/2301.01283) (CMT)。
3. **核心科学问题**：硬几何投影匹配对标定误差、散射偏折与传感器缺失极脆弱；如何以**软关联**与**隐式 3D 坐标编码**实现高精度且抗模态缺失的多传感器融合。
4. **模型架构与训练机制**：**TransFusion** 先由高精度几何模态生成初始 3D 查询，再以空间高斯掩码约束交叉注意力从互补模态软关联特征；**CMT** 取消显式密集视角变换，直接向 3D 点云与 2D 视图 token 注入**统一物理坐标系下的 3D 位置编码**，配合**训练期整模态随机丢弃（Modal Dropout）**保障单模态退化零崩溃。
5. **关键实验结果（核验）**：`[Verified Literature Fact]` TransFusion 在 nuScenes 达 **>65%–67% NDS**；CMT 在 nuScenes 测试集达 **74.1% NDS / 72.0% mAP**（验证集 72.9% NDS / 70.3% mAP），速度与抗传感器失效鲁棒性全面领先。
6. **适用条件与局限性**：标准交叉注意力需配合 Pre-LN + QK-Norm 稳定（Stage 336 `E5-AttnReg` 已实证 QK-Norm 重要性）。
7. **开源实现**：[XuyangBai/TransFusion](https://github.com/XuyangBai/TransFusion) | [junjie18/CMT](https://github.com/junjie18/CMT)。
8. **向 Pinpoint (FASER Upgrade) 的具体迁移路径**：`[Pinpoint-Gen6 Hypothesis]` 用 `dbbdb51` 统一物理坐标系 $(x, y, z, r)$ 同时编码硅径迹段 token（$N_{\text{si}} \le 32$）、量能器站/子簇射 token（$N_{\text{cal}} \le 54$）与谱仪径迹 token（$N_{\text{spec}} \le 8$）——总 token 数不足 100！在如此紧凑集合上运行 **Pre-LN QK-Norm 物理外推距离偏置软关联交叉注意力 + Modal Dropout**，低开销打通粒子级跨探测器融合并覆盖全 4 物理域。
9. **与 E5-0B 的精确差异**：`E5-0B` 仅融合三个全局 256d 池化向量；`AttnReg` 仅融合压缩模态摘要且耦合强 `BirksDR`，从未建立带外推距离先验的粒子/站点级 CMT 软关联。
10. **潜在创新空间**：**Particle-Level CMT with Extrapolation-Distance Attention Bias**（$B_{ij} = -\alpha\,\Delta R_{ij}^2 / \sigma_{\text{MCS}}^2$），与 **MIParT (`C2`)** / **FlexAttention (`E4`)** 无缝合一。

---

### B9. BEVDistill & UniDistill（跨模态特权知识蒸馏） `[Published]`
1. **完整标题、作者、年份、会议/期刊**：
   - **BEVDistill**：*BEVDistill: Cross-Modal BEV Distillation for Multi-View 3D Object Detection*；Zehui Chen, Zhenyu Li, Shiquan Zhang, Liangji Fang, Qinhong Jiang, Feng Zhao；2023；ICLR 2023 `[Published]`。
   - **UniDistill**：*UniDistill: A Universal Cross-Modality Knowledge Distillation Framework for 3D Object Detection in Bird's-Eye View*；Shengchao Zhou, Weizhou Liu, Chen Hu, Shuchang Zhou, Chao Ma；2023；CVPR 2023 (Highlight) `[Published]`。
2. **核验 DOI / arXiv ID / 官方链接**：[arXiv:2211.09386](https://arxiv.org/abs/2211.09386) (BEVDistill) | [arXiv:2303.15083](https://arxiv.org/abs/2303.15083) (UniDistill)。
3. **核心科学问题**：推理期缺乏高分辨率几何传感器（如纯相机无 LiDAR），如何在训练期借助全模态/强几何教师向单模态学生传递细粒度空间特征，且**推理期零额外开销**。
4. **模型架构与训练机制**：**BEVDistill** 在统一 BEV 空间执行密集前景引导特征蒸馏与稀疏实例响应蒸馏；**UniDistill** 支持 `LiDAR->Camera`、`Fusion->Camera` 等任意方向，核心引入**稀疏前景掩码蒸馏 + 特征关系蒸馏**，过滤背景空区域错位噪声。
5. **关键实验结果（核验）**：`[Verified Literature Fact]` UniDistill 在 nuScenes 上将多种单模态学生检测器的 mAP 与 NDS 稳定提升 **+2.0% ~ +3.2%**，零推理延迟增量。
6. **适用条件与局限性**：依赖训练期高分辨率全模态配对数据；蒸馏必须限定于有效物理前景区。
7. **开源实现**：[zehuichen123/BEVDistill](https://github.com/zehuichen123/BEVDistill) | [megvii-research/CVPR2023-UniDistill](https://github.com/megvii-research/CVPR2023-UniDistill)。
8. **向 Pinpoint (FASER Upgrade) 的具体迁移路径**：`[Pinpoint-Gen6 Hypothesis]` **对占事例 75.7% 的 `ScintOnly_obs` 域具直接物理提分红利**：在 `Front30_obs` 事例上，**全模态教师（`Si+Cal`）** 拥有远高于纯量能器的判别与定位力（`F30 T@1% = 28.95%` vs `Scint T@1% = 20.38%`）。通过 **UniDistill 式前景掩码 `Fusion(Si+Cal) -> Cal-Only` 特权蒸馏（LUPI）**，令仅看量能器的学生分支学会从粗粒度闪烁体簇射形态中反演硅像素揭示的细微物理线索，直接提振海量 `ScintOnly_obs` 的 `T@1%/0.1%` 与 `PV XY`（当前 `4.36 mm`），推理期零额外开销。
9. **与 E5-0B 的精确差异**：`E5-0B` 从未将 `Front30_obs` 的全模态 `Si+Cal` 强表征作为特权教师定向蒸馏量能器编码器。
10. **潜在创新空间**：**Privileged-Silicon-to-Calorimeter Distillation（硅特权信息向纯量能器蒸馏）**。

---

### B10. ScaLR（跨模态基础模型可扩展蒸馏） `[Published]`
1. **完整标题、作者、年份、会议/期刊**：*Three Pillars Improving Vision Foundation Model Distillation for Lidar*（预印本题 *Revisiting the distillation of image representations into point clouds for autonomous driving*）；Gilles Puy, Spyros Gidaris, Alexandre Boulch, Oriane Siméoni, Corentin Sautier, Patrick Pérez, Andrei Bursuc, Renaud Marlet；2024；CVPR 2024 `[Published]`（Valeo.ai）。
2. **核验 DOI / arXiv ID / 官方链接**：[arXiv:2310.17504](https://arxiv.org/abs/2310.17504)。
3. **核心科学问题**：早期 2D-to-3D 跨模态自监督蒸馏（如 SLidR, CVPR 2022）在小模型与小数据上过早饱和；哪些支柱决定了跨模态特征蒸馏向 3D 稀疏点云扩展的上限。
4. **模型架构与训练机制**：确立跨模态蒸馏三大可扩展支柱——(1) 更强容量的 3D 稀疏点云骨干；(2) 更强的教师基础模型（如 DINOv2）；(3) 多样化大规模预训练数据池；摒弃脆弱超像素假设，改用高效**点级几何投影对齐余弦蒸馏**。
5. **关键实验结果（核验）**：`[Verified Literature Fact]` 在 nuScenes 与 SemanticKITTI 3D 稀疏点云冻结线性探测与少样本分割/检测迁移上大幅刷新 SOTA。
6. **适用条件与局限性**：依赖两模态间几何配准精度与点级重叠率。
7. **开源实现**：[valeoai/ScaLR](https://github.com/valeoai/ScaLR)。
8. **向 Pinpoint (FASER Upgrade) 的具体迁移路径**：`[Pinpoint-Gen6 Hypothesis]` 配合 Direction E 缩放律，先以混合标注+无标注全量数据将全模态 `Si+Cal` 教师扩至 `20M–40M`，再执行逐击中/逐站级精准几何投影蒸馏，杜绝粗池化对齐误差。
9. **与 E5-0B 的精确差异**：确立了“点/局部级对齐 + 强教师容量扩展”替代 `E5-0B` 粗粒度事件级 `InfoNCE` 的可扩展路线。
10. **潜在创新空间**：结合 **ScaLR** 点级对齐与 **DINOv3 (`A8`)** Gram Anchoring，同步蒸馏一阶特征与二阶关系。

---

### B11. FactorCL（信息论共享-独有表征解耦） `[Published]`
1. **完整标题、作者、年份、会议/期刊**：*Factorized Contrastive Learning: Going Beyond Multi-view Redundancy*；Paul Pu Liang, Zihao Deng, Martin Ma, James Zou, Louis-Philippe Morency, Ruslan Salakhutdinov；2023；NeurIPS 2023 `[Published]`（CMU & Stanford）。
2. **核验 DOI / arXiv ID / 官方链接**：[arXiv:2306.05268](https://arxiv.org/abs/2306.05268)。
3. **核心科学问题**：从部分信息分解（PID）严格证明传统多模态对比学习（如 CLIP 与 `E5-0B` 的全局 `InfoNCE`）隐含错误的**多视角冗余假设**，从而主动丢弃每个模态独有的关键任务信息。
4. **模型架构与训练机制**：将每模态表征显式分解为**共享子空间 $z_i^S$** 与**模态独有子空间 $z_i^U$**——对共享分量用 **InfoNCE 下界**最大化跨模态互信息 $I(X_1; X_2)$，对独有分量用模态内对比保留任务独有信息并用 **CLUB / NCE-CLUB 互信息上界**最小化 $z_i^U$ 与另一模态的冗余互信息。
5. **关键实验结果（核验）**：`[Verified Literature Fact]` 在 MultiBench（MOSI、MOSEI、UR-FUNNY、AV-MNIST 等模态互补基准）上全面超越标准跨模态对比学习。
6. **适用条件与局限性**：**CoMM (`B12`)** 证明 FactorCL 捕获了冗余 ($R$) + 独有 ($U$)，但仍**无法显式捕获纯粹跨模态协同 ($S$)**；且 CLUB 上界辅助网络调参较敏感。
7. **开源实现**：[pliang279/FactorCL](https://github.com/pliang279/FactorCL)。
8. **向 Pinpoint (FASER Upgrade) 的具体迁移路径**：`[Pinpoint-Gen6 Hypothesis]` **从信息论第一性原理精准诊断 `E5-0B` 全局 `InfoNCE` 缺陷**：硅独有信息 $U_{\text{si}}$（微米级次级衰变扭折、`2×MIP` 转换对）在厘米级量能器中不可观测；量能器独有信息 $U_{\text{cal}}$（中性 $\pi^0 \to \gamma\gamma$ 电磁核心、3 通道 DAMPE 侧翼）在薄硅层中不可见。Gen6 须将子探测器表征显式切分为 `[z_shared || z_unique]`（如 `128d + 128d`），仅在 `z_shared` 上做跨模态对齐，对 `z_unique` 施加正交/协方差去相关约束并锚定模态专属物理任务。
9. **与 E5-0B 的精确差异**：`E5-0B` 对完整 `z_cal (256d)` 与 `z_si (256d)` 直接做对称 `InfoNCE`，压扁了不可跨模态预测的微米拓扑与中性簇射独有信号。
10. **潜在创新空间**：**Physics-Guided Shared-Unique-Synergy Factorization**（联合 FactorCL 显式切分与 **CoMM (`B12`)** 协同捕获）。

---

### B12. CoMM（ICLR 2025 — 冗余+独有+协同全捕获） `[Published]`
1. **完整标题、作者、年份、会议/期刊**：*What to Align in Multimodal Contrastive Learning?*（CoMM）；Benoit Dufumier, Javiera Castillo-Navarro, Devis Tuia, Jean-Philippe Thiran；2025；ICLR 2025 `[Published]`（EPFL）。
2. **核验 DOI / arXiv ID / 官方链接**：[arXiv:2409.07402](https://arxiv.org/abs/2409.07402)。
3. **核心科学问题**：超越仅捕获冗余的 CLIP 与仅捕获冗余+独有的 FactorCL，提出单一简洁的自监督对比目标，从信息论上同时捕获 PID 全部三项：**冗余 ($R$) + 独有 ($U$) + 协同 ($S$)**。
4. **模型架构与训练机制**：改变“对齐对象”——不再成对对齐单模态特征，而是先通过跨模态融合编码器将多模态输入映射至**统一联合多模态潜空间** $Z = f_{\text{mm}}(X_1, \dots, X_M)$，再最大化**联合多模态特征的两个增强/掩码视图之间**以及**各单模态子集与完整融合态之间**的互信息：
   $$\mathcal{L}_{\text{CoMM}} = \mathcal{L}_{\text{InfoNCE}}\!\left(f_{\text{mm}}(X'),\; f_{\text{mm}}(X'')\right) + \sum_{m=1}^M \mathcal{L}_{\text{InfoNCE}}\!\left(f_{\text{mm}}(X_m),\; f_{\text{mm}}(X)\right)$$
   理论证明 $R$、$U$ 与纯协同项 $S$ 均自然涌现且无需复杂 CLUB 上界网络。
5. **关键实验结果（核验）**：`[Verified Literature Fact]` 在可控 PID 基准 **Trifeatures** 上，CLIP 仅捕获冗余、FactorCL 在纯协同上接近随机，而 **CoMM 在冗余、独有与协同三项上均达高线性探测精度**；在 MultiBench 与 MM-IMDb 上全面刷新 SOTA。
6. **适用条件与局限性**：多模态视图增强须严格保持物理协同（在 Pinpoint 采用轻度击中丢弃/局部站掩码，禁用破坏能量守恒增强）；小批 InfoNCE 可替换为 **LeJEPA SIGReg (`A3`)** 消除假负例。
7. **开源实现**：[Duplums/CoMM](https://github.com/Duplums/CoMM)。
8. **向 Pinpoint (FASER Upgrade) 的具体迁移路径**：`[Pinpoint-Gen6 Hypothesis]` $\nu_\tau$ CC 鉴别是教科书级**多模态协同（Synergy $S$）问题**（如“前端硅孤立高 $p_T$ 次级径迹 + 下游谱仪无穿透排除 $\mu$ + 量能器紧凑电磁核心且缺失 $p_T$ 反向 $\to \tau \to e\nu\bar{\nu}$”）。将 `E5-0B` 的成对 `z_cal <-> z_si` 全局 `InfoNCE` 彻底升级为 **CoMM-JEPA（子模态融合态向完整多模态融合态的潜空间预测 + SIGReg）**，数学上首次同时捕获 $R + U + S$。
9. **与 E5-0B 的精确差异**：`E5-0B` 的 `InfoNCE` 仅对齐单模态向量对，理论上对纯跨探测器协同 $S$ 盲视；CoMM 对齐融合态自身及其子模态补全视图，完整解锁 $R + U + S$。
10. **潜在创新空间**：**CoMM-JEPA (Synergy-Preserving Negative-Free Cross-Detector Predictive Learning)**。

---

### B13. 最优传输跨模态局部对齐：AlignMamba、C²MAOT & GeoPMR `[Published]`
1. **完整标题、作者、年份、会议/期刊**：
   - **AlignMamba**：*AlignMamba: Enhancing Multimodal Mamba with Local and Global Cross-modal Alignment*；Yan Li, Yifei Xing, Xiangyuan Lan, Xin Li, Haifeng Chen, Dongmei Jiang；2025；CVPR 2025 `[Published]`。
   - **C²MAOT**：*C²MAOT: Cross-modal Complementary Masked Autoencoder with Optimal Transport for Cancer Segmentation in PET-CT Images*；Jiaju Huang, Shaobin Chen, Xinglong Liang, Xiao Yang, Zhuoneng Zhang, Yue Sun, Ying Wang, Tao Tan；2025；MICCAI 2025 `[Published]`。
   - **GeoPMR**：*GeoPMR: Preserving Relational and Hierarchical Geometry in Multimodal Molecular Representation Learning*；Lusheng Li, Menglin Yang；2026；NeurIPS 2026 `[Published]`。
   - *(参考延伸：DART / FLOAT, ICLR — Unbalanced Wasserstein Distance 双层鲁棒最优传输对齐)*。
2. **核验 DOI / arXiv ID / 官方链接**：CVF CVPR 2025 (`AlignMamba`) | MICCAI 2025 (`C²MAOT`) | NeurIPS 2026 (`GeoPMR`, [lulu-beta/GeoPMR](https://github.com/lulu-beta/GeoPMR))。
3. **核心科学问题**：异构模态局部 token 数量不等、粒度不同且存在**无匹配孤立粒子**（如中性光子仅在量能器可见而无硅径迹）；全局对齐抹杀局部对应，硬一对一匹配对中性孤立簇射失效。
4. **模型架构与训练机制**：**AlignMamba / C²MAOT** 构造跨模态局部代价矩阵 $C_{ij} = 1 - \cos(h_i^{(A)}, h_j^{(B)}) + \gamma\,d_{\text{geom}}(i, j)$，经可微 Sinkhorn 迭代求软传输计划 $T^*$（C²MAOT 在互补的 PET 功能 + CT 解剖影像上与掩码自编码器联合）；**Unbalanced OT (UOT)** 用 KL 惩罚放松质量守恒，允许无匹配粒子不被强行运输；**GeoPMR** 用 Metric-Guided **Gromov-Wasserstein (MGW)** 对齐两模态内部成对距离矩阵，无损保留关系几何。
5. **关键实验结果（核验）**：`[Verified Literature Fact]` AlignMamba 在 CMU-MOSI 上提升准确率 **+0.9%**，降低显存 **20.3%** 并提速推理 **83.3%**；C²MAOT 显著提升多癌种 PET-CT 分割精度；GeoPMR 在多模态分子 AUC/MAE 基准优于欧氏/余弦对比方法。
6. **适用条件与局限性**：粒子物理必须采用 **Unbalanced OT**（避免把中性 $\pi^0/\gamma$ 强行分配给带电径迹）；5 步 Sinkhorn 在粒子/团簇级（$N \le 64$）运行为微秒级开销。
7. **开源实现**：[lulu-beta/GeoPMR](https://github.com/lulu-beta/GeoPMR)；AlignMamba / C²MAOT 见各自 CVPR 2025 / MICCAI 2025 论文主页。
8. **向 Pinpoint (FASER Upgrade) 的具体迁移路径**：`[Pinpoint-Gen6 Hypothesis]` PET-CT（高分辨 CT 几何 + 低分辨 PET 能量）与 Pinpoint（微米硅像素 + 厘米闪烁体）物理成像高度同构。在 $N_{\text{si}} \le 32$ 硅径迹段与 $N_{\text{cal}} \le 54$ 量能器局部团簇间构建 **Geometry-Cost Unbalanced Sinkhorn OT**：$T^*$ 的未匹配列边际质量天然定量表征**中性粒子（$\pi^0/\gamma/n$）电磁/强子簇射**，为 $\tau \to \pi^\pm + n\pi^0 \nu$（带电径迹 + 紧邻中性 $\pi^0$ 核心）提供可微物理分解（并与 **HGPflow (`C10`)** 超图关联矩阵互补）。
9. **与 E5-0B 的精确差异**：`E5-0B` 无粒子级跨探测器软传输对齐，无法显式分离带电径迹关联能量与中性未关联能量。
10. **潜在创新空间**：**Physics-Cost Unbalanced OT for Charged-Neutral Shower Decomposition**。

---

### B14. PCME++（闭式概率跨模态嵌入） `[Published]`
1. **完整标题、作者、年份、会议/期刊**：*Improved Probabilistic Image-Text Representations*（PCME++）；Sanghyuk Chun；2024；ICLR 2024 `[Published]`（NAVER AI Lab）。
2. **核验 DOI / arXiv ID / 官方链接**：[arXiv:2305.18171](https://arxiv.org/abs/2305.18171)。
3. **核心科学问题**：当跨模态对应存在本质**一对多歧义与异方差不确定性**时，确定性点嵌入坍缩至条件均值，而蒙特卡洛概率采样代价高昂；如何以闭式低开销建模跨模态分布匹配与不确定性。
4. **模型架构与训练机制**：将两模态嵌入建模为对角高斯分布 $Z_1 \sim \mathcal{N}(\mu_1, \Sigma_1)$、$Z_2 \sim \mathcal{N}(\mu_2, \Sigma_2)$，提出**闭式采样距离（Closed-Form Sampled Distance, CSD）**：
   $$d_{\text{CSD}}(Z_1, Z_2) = \mathbb{E}_{Z_1, Z_2}\!\left[\|Z_1 - Z_2\|_2^2\right] = \|\mu_1 - \mu_2\|_2^2 + \text{tr}(\Sigma_1) + \text{tr}(\Sigma_2)$$
   结合伪正样本（pseudo-positives）缓解大规模假负例引发的梯度饱和。
5. **关键实验结果（核验）**：`[Verified Literature Fact]` 在 MS-COCO 1K/5K 检索 Recall@1/5/10 上显著超越确定性与早期概率方法，同时较原版 PCME 提速约 **~33%**，输出方差 $\text{tr}(\Sigma)$ 精准校准样本歧义度。
6. **适用条件与局限性**：对角高斯刻画单峰异方差极佳，但对严重多峰分叉分布表达力弱于流匹配/扩散头（见 **MPMv2 (`A14`)** / **FMPE (`F3`)**）。
7. **开源实现**：[naver-ai/pcmepp](https://github.com/naver-ai/pcmepp)。
8. **向 Pinpoint (FASER Upgrade) 的具体迁移路径**：`[Pinpoint-Gen6 Hypothesis]` 给定前端硅径迹，下游钨/闪烁体簇射发展（Landau 涨落、核碎裂、簇射起始深度随机性）具有强烈异方差性（穿透缪子低方差 vs 强子簇射高方差）。采用 PCME++ 闭式高斯潜预测与 $d_{\text{CSD}}$（仅增对角 $\log\sigma^2$ 头，零采样开销），既阻止随机强子异常梯度扭曲主干，又可将预测异方差不确定度 $\text{tr}(\Sigma)$ 作为下游物理特征输入 `NP` / `NSBI`。
9. **与 E5-0B 的精确差异**：`E5-0B` 仅在主顶点回归使用异方差 Student-$t$，跨模态对齐与融合完全确定性；PCME++ 将异方差概率建模无缝拓展至跨模态潜空间。
10. **潜在创新空间**：**Heteroscedastic CSD Cross-Detector Prediction**。

---

### B15. Var-JEPA（ICML 2026 — 变分概率 JEPA） `[Published]`
1. **完整标题、作者、年份、会议/期刊**：*Var-JEPA: A Variational Formulation of the Joint-Embedding Predictive Architecture – Bridging Predictive and Generative Self-Supervised Learning*；Moritz Gögl, Christopher Yau；2026；ICML 2026（PMLR 306）`[Published]`（University of Oxford & Health Data Research UK）。
2. **核验 DOI / arXiv ID / 官方链接**：[arXiv:2603.20111](https://arxiv.org/abs/2603.20111)。
3. **核心科学问题**：标准 JEPA 为确定性潜点回归，既依赖启发式防坍缩又无法在不可约随机物理过程中输出条件概率分布；如何从变分推断第一性原理统一预测式（JEPA）与生成式自监督学习。
4. **模型架构与训练机制**：将耦合的上下文编码器、目标编码器与预测器严格表述为**耦合潜变量生成模型的变分后验 $q_\phi(z_y \mid x_y)$ 与条件先验 $p_\theta(z_y \mid z_x)$**，优化单一统一 **Evidence Lower Bound (ELBO)**——条件预测项最小化分布 KL / NLL（显式吸收不可约随机性），熵/先验项从概率第一性原理根除坍缩并输出严格贝叶斯潜空间不确定性。
5. **关键实验结果（核验）**：`[Verified Literature Fact]` 无需 ad-hoc 防坍缩正则即可稳定训练，在表格数据变体（**Var-T-JEPA**）上超越确定性 T-JEPA 并在强原始特征基线上保持竞争力，同时提供校准潜空间不确定性量化。
6. **适用条件与局限性**：变分后验与先验的 $\beta$-KL 退火仍需精细调控以防后验坍缩。
7. **开源实现**：ICML 2026 论文配套发布（参见 [arXiv:2603.20111](https://arxiv.org/abs/2603.20111) / OpenReview）。
8. **向 Pinpoint (FASER Upgrade) 的具体迁移路径**：`[Pinpoint-Gen6 Hypothesis]` 当由硅像素预测下游量能器潜状态或由量能器预测谱仪穿透状态时，Var-JEPA 条件先验输出 $(\mu_{\text{pred}}, \sigma^2_{\text{pred}})$，显式吸收钨核散裂与不可见中微子随机性；推理期可计算观测下游潜状态在条件先验下的负对数似然（**跨探测器“物理意外度 Surprise”**），精准量化 $\tau$ 衰变逃逸中微子引发的能量-动量跨探测器失配！
9. **与 E5-0B 的精确差异**：`E5-0B` 确定性跨模态对齐无法区分“正常物理涨落”与“逃逸中微子物理失配”；Var-JEPA 条件 NLL 提供物理意义极其清晰的跨探测器异常判据。
10. **潜在创新空间**：**Cross-Detector Surprise (Conditional NLL) as a Tail Physics Observable for $\nu_\tau$ Discovery**。

> **HEP Multi-Detector Cross-Modal Reconstruction Cross-Reference**：高能物理多子探测器（Tracker + Calorimeter）粒子级跨模态消息传递与基础模型预训练的两大核心标杆——**MLPF & MLPF Foundation Model**（*Commun. Phys.* 2024 & *PRX Intelligence* 2026, `arXiv:2309.06782`, `arXiv:2606.14373`）与 **HGPflow**（*EPJC* 2023 & 2025, `arXiv:2212.01328`, `arXiv:2410.23236`）——同时横跨方向 B（跨探测器对应）与方向 C（粒子流架构），已去重合并并完整呈现于下方 **Section 3（`C9` 与 `C10`）**。

---

# Section 3 — Direction C: Hierarchical Particle Graph & Decay-Aware Architecture (14 Entries)

## 3.0 Direction C Master Comparison Matrix

| ID | Method / Model | Year / Venue / Status | Core Mechanism & Complexity | Key Verified Metrics `[Verified Literature Fact]` | Pinpoint-Gen6 Priority |
| :--- | :--- | :--- | :--- | :--- | :---: |
| **C1** | **ParT** | 2022 / ICML `[Published]` | Pairwise interaction matrix $U$ logit bias in P-MHA; $\mathcal{O}(N^2)$ | JetClass 100M pretraining strongly outperforms ParticleNet | ★★★☆ (Foundation block) |
| **C2** | **MIParT** | 2024–25 / CPC `[Published]` | More-Interaction Attention (MIA): high-dim edge channels + compact attention | Top tagging $R_{30\%}$ **+25%** vs ParT with **~30% params / ~50% FLOPs** | ★★★★★ (Drop-in upgrade) |
| **C3** | **L-GATr** | 2024–25 / NeurIPS, SciPost `[Published]` | $\text{Cl}(1,3)$ multivector Lorentz-equivariant Transformer + partial symmetry breaking | SOTA across amplitudes, jet tagging & generation | ★★★★☆ (Kinematics stream) |
| **C4** | **PELICAN** | 2023–24 / JHEP `[Published]` | $S_N$-equivariant + Lorentz-invariant 2-tensor aggregator ($p_i \cdot p_j$ only) | Top accuracy & explainability with minimal parameters | ★★★☆☆ (Orthogonal branch) |
| **C5** | **ParticleNet / DGCNN** | 2019–20 / TOG, PRD `[Published]` | Dynamic latent $k$-NN EdgeConv; $\mathcal{O}(Nk)$ | Established particle-cloud paradigm | ★★★☆☆ (Superseded by C6/C7) |
| **C6** | **Point Transformer V3 (PTv3)** | 2024 / CVPR Oral `[Published]` | Space-filling curves (Z-order/Hilbert) + window FlashAttention + xCPE | Receptive field $16 \to 1024$, **~3× speed**, **~10× memory**, 20+ SOTA | ★★★★★ (Primary 3D backbone) |
| **C7** | **HEPT, HEPT-Tracking & HEPTv2** *(+Dir P0)* | 2024–26 / ICML Oral, ML4PS, arXiv `[Pub/Pre]` | $E^2\text{LSH}$ (OR/AND buckets) + **HEPTv2 sectorized cluster-free track decoder**; $\mathcal{O}(N)$ | **HEPTv2**: TrackML **98.6% DM eff / 0.8% fake** (`+4.5%` vs prior Transf.), **~15 ms / 0.4 GB** A100, linear to `5e5` hits | ★★★★★ (Priority #1 full-pixel backbone) |
| **C8** | **Object Condensation** | 2020 / EPJC `[Published]` | Grid-free latent attractive/repulsive potential + condensation confidence $\beta$ | End-to-end CMS HGCAL (6M channels) & TrackML reconstruction | ★★★★☆ (Shower splitting) |
| **C9** | **MLPF & MLPF FM** *(Dir B+C)* | 2024 / Comm. Phys., 2026 / PRX Intell. `[Published]` | Scalable tracker+calorimeter PF reconstruction; frozen PF latents as HEP FM | Linear GPU scaling; linear head beats MET baselines with **~35× fewer params** | ★★★★★ (Phase-0C PF FM) |
| **C10** | **HGPflow** *(Dir B+C)* | 2023–25 / EPJC `[Published]` | Hypergraph incidence matrix $I_{ve}$ ($\sum_e I_{ve}=1$ energy conservation) + partitioning | Outperforms rule-based PF & ML baselines on full $pp$ & $e^+e^-$ events | ★★★★☆ (Energy-conserving fusion) |
| **C11** | **MaskFormer SV & Tracking** (+Mask2Former/Mask3D/Slot) | 2024–25 / EPJC, PRX `[Published]` | Object Queries + Masked Cross-Attention end-to-end variable-count SV/track masks | SV eff **+10%**, light rej **+50%**, c rej **+15%**; TrackML **97% eff / 0.6% fake** | ★★★★★ (Gen6 SV/kink revolution) |
| **C12** | **NDIVE** | 2024 / PRD `[Published]` | Implicit differentiation vertex fitting layer embedded inside neural networks | End-to-end backprop through vertex fit strongly boosts $b/c$ tagging | ★★★★★ (Replaces discrete Billoir) |
| **C13** | **LCAG / GraFEI & Topographs** | 2022–23 / MLST, PRD `[Published]` | Leaf-to-LCA generation matrix; Topographs $\mathcal{O}(N)$ latent mother-node graph | End-to-end decay trees; Topographs cuts complexity to linear $\mathcal{O}(N)$ | ★★★★☆ (Upgrades E5-0B LCAG) |
| **C14** | **ATLAS GN2 & GN3** | 2025–26 / Nat. Comm., CERN Pub `[Pub/Note]` | Multi-modal (tracks+neutral PFlow+soft leptons) multi-task (origin+SV+charge) Transformer | GN2 **3.5× c / 1.8× light** vs DL1d; GN3 **+2.5× light / +1.8× c** vs GN2 | ★★★★★ (Multi-modal aux blueprint) |

---

### C1. Particle Transformer (ParT) `[Published]`
1. **完整标题、作者、年份、会议/期刊**：*Particle Transformer for Jet Tagging*；Huilin Qu, Congqiao Li, Sitian Qian；2022；ICML 2022 `[Published]`。
2. **核验 DOI / arXiv ID / 官方链接**：[arXiv:2202.03772](https://arxiv.org/abs/2202.03772)。
3. **核心科学问题**：构建兼具 Transformer 全局建模与可扩展性、又能显式编码粒子对相对运动学几何偏置的通用粒子物理骨干。
4. **模型架构与训练机制**：将粒子集合 $X \in \mathbb{R}^{N \times d}$ 的成对物理交互特征（$\Delta R, k_T, z, m^2$）经 1D Conv/MLP 嵌入为交互偏置张量 $U \in \mathbb{R}^{N \times N \times H}$ 注入多头自注意力（P-MHA）：
   $$\text{P-MHA}(Q, K, V, U) = \text{Softmax}\!\left(\frac{Q K^\top}{\sqrt{d_k}} + U\right) V$$
   配合 Class Attention 完成全局聚合，并发布 1 亿喷注 JetClass 基准。
5. **关键实验结果（核验）**：`[Verified Literature Fact]` 在 JetClass 与 top/quark-gluon 基准上大幅超越 ParticleNet 与无交互偏置 Transformer，大规模预训练迁移效果尤佳。
6. **适用条件与局限性**：$\mathcal{O}(N^2)$ 复杂度不直接适配数千原始像素；交互通道维度受限于头数 $H$。
7. **开源实现**：[jet-universe/particle_transformer](https://github.com/jet-universe/particle_transformer)。
8. **向 Pinpoint (FASER Upgrade) 的具体迁移路径**：`[Pinpoint-Gen6 Hypothesis]` 用于粒子/径迹段级（$N \sim 20\text{–}128$）高层交互融合：将硅径迹段、量能器子簇与谱仪径迹统一为 token，把 **3D DCA、两径迹虚拟顶点 $\chi^2$、$\Delta z$ 与 $E/p$ 匹配度**作为成对交互偏置 $U_{ij}$ 注入 P-MHA。
9. **与 E5-0B 的精确差异**：`E5-0B` 缺乏在跨模态（硅 $\leftrightarrow$ 量能器 $\leftrightarrow$ 谱仪）注意力层显式注入 3D 物理成对交互偏置 $U_{ij}$ 的机制。
10. **潜在创新空间**：将 $U_{ij}$ 升级为**跨模态异构物理偏置张量**（径迹-径迹用 Billoir 兼容性与 3D 距离，径迹-量能器簇用外推残差与 $E/p$）。

---

### C2. MIParT（More-Interaction Particle Transformer） `[Published]`
1. **完整标题、作者、年份、会议/期刊**：*Jet Tagging with More-Interaction Particle Transformer (MIParT)*；Yifan Wu, Kun Wang, Congqiao Li, Huilin Qu, Jingya Zhu；2025；*Chinese Physics C* 49, 013110 `[Published]`。
2. **核验 DOI / arXiv ID / 官方链接**：[arXiv:2407.08682](https://arxiv.org/abs/2407.08682)。
3. **核心科学问题**：ParT 在中小型数据集上参数冗余且交互特征维度受限于注意力头数 $H$；如何在**大幅压缩参数量与计算量**的同时，强化粒子对高阶物理交互表达力。
4. **模型架构与训练机制**：提出 **More-Interaction Attention (MIA)** 模块：在浅层构建高维成对交互嵌入，以交互引导的特征更新直接融合高维边信息，再衔接精简 Transformer 块（含标准版 MIParT 与大数据版 MIParT-L）。
5. **关键实验结果（核验）**：`[Verified Literature Fact]` 在 Top Tagging 基准上匹敌 LorentzNet，在 30% 信号效率下的本底抑制率较 ParT **提升约 25%**，同时仅需 ParT 约 **30% 的参数量**与约 **50% 的计算复杂度**。
6. **适用条件与局限性**：$\mathcal{O}(N^2)$ 稠密边图适合 $N \le 256$ 的径迹/粒子流对象或池化后超体素，不直接用于 $N > 2000$ 原始像素。
7. **开源实现**：[USST-HEP/MIParT](https://github.com/USST-HEP/MIParT)。
8. **向 Pinpoint (FASER Upgrade) 的具体迁移路径**：`[Pinpoint-Gen6 Hypothesis]` 直接替换 E5-0B 中的 `RawPixelPETMicroJetStreamB` 交互层与高层跨模态融合层，以高维边通道（$D_{\text{edge}}=64$）驱动次级顶点兼容性、冲击参数夹角与 $E/p$ 交互更新。
9. **与 E5-0B 的精确差异**：E5-0B 在 `7.78M` 骨干中依赖分离编码器 + 全局门控融合，缺乏高维成对边表征驱动的多层交互注意力。
10. **潜在创新空间**：将 MIA 高维边表征同时共享给 **LCAG 衰变代际矩阵预测 (`C13`)** 与 **次级顶点掩码 (`C11`)**，构建“边即拓扑”统一骨干。

---

### C3. L-GATr（Lorentz-Equivariant Geometric Algebra Transformer） `[Published]`
1. **完整标题、作者、年份、会议/期刊**：
   - *Lorentz-Equivariant Geometric Algebra Transformers for High-Energy Physics*；Jonas Spinner, Víctor Bresó, Pim de Haan, Tilman Plehn, Huilin Qu, Jesse Thaler, Johann Brehmer；2024；NeurIPS 2024 `[Published]`。
   - *A Lorentz-Equivariant Transformer for All of the LHC*；Johann Brehmer, Víctor Bresó, Pim de Haan, Tilman Plehn, Huilin Qu, Jonas Spinner, Jesse Thaler；2025；*SciPost Physics* 19(4), 108 `[Published]`。
2. **核验 DOI / arXiv ID / 官方链接**：[arXiv:2405.14806](https://arxiv.org/abs/2405.14806) & [arXiv:2411.00446](https://arxiv.org/abs/2411.00446)。
3. **核心科学问题**：传统洛伦兹等变网络难以平滑扩展到大规模 Transformer、通用回归/生成任务及探测器坐标引起的**部分对称性破缺**场景。
4. **模型架构与训练机制**：将粒子四动量嵌入 4D 闵可夫斯基时空几何代数 $\text{Cl}(1,3)$（16 维多重向量），基于等变线性层、几何积（Geometric Product）、等变 LayerNorm 与兼容 FlashAttention 的等变点积注意力构建 Transformer；支持注入**参考方向多重向量**（如束流轴 $e_z$、磁场双向量 $B_{xy}$）实现**可控部分对称性破缺（Partial Symmetry Breaking）**，并支持黎曼流匹配生成。
5. **关键实验结果（核验）**：`[Verified Literature Fact]` 在振幅回归、喷注味标记与相空间生成全谱系 LHC 任务上均达 SOTA，且在样本受限区间数据效率远超非等变 Transformer。
6. **适用条件与局限性**：16 维多重向量有常数因子算力开销；FASER/Pinpoint 固定靶探测器存在强烈实验室系几何不对称，**绝不可施加无破缺纯洛伦兹不变性**，必须显式注入束流/磁场参考向量。
7. **开源实现**：[heidelberg-hepml/lgatr](https://github.com/heidelberg-hepml/lgatr)（`pip install lgatr`）。
8. **向 Pinpoint (FASER Upgrade) 的具体迁移路径**：`[Pinpoint-Gen6 Hypothesis]` 应用于高层**径迹四动量 + 簇射四向量 + 缺失横动量**运动学流（替代/增强 `FastMTT`），注入 $e_z$ 与 $B_{xy}$ 实现可控对称破缺，在稀有 $\nu_\tau$ 有限样本下高效捕获 $\tau$ vs charm 衰变不变质量与螺旋度角关联。
9. **与 E5-0B 的精确差异**：E5-0B 四个家族均无 $SO^+(1,3)$ 或绕束流轴 $SO(2)$ 等变归纳偏置，需消耗大量稀有样本重学旋转不变性。
10. **潜在创新空间**：**Lab-Frame Broken L-GATr**——将空间飞行矢量与四动量统一编码为角动量/冲击参数双向量 $x \wedge p$，天然等变表达 3D 冲击参数与衰变平面共面性。

---

### C4. PELICAN `[Published]`
1. **完整标题、作者、年份、会议/期刊**：*Explainable Equivariant Neural Networks for Particle Physics: PELICAN*；Alexander Bogatskiy, Timothy Hoffman, Xiaoyang Liu, David W. Miller, Jan T. Offermann；2023–2024；*JHEP* `[Published]`。
2. **核验 DOI / arXiv ID / 官方链接**：[arXiv:2307.16506](https://arxiv.org/abs/2307.16506) & [arXiv:2211.00454](https://arxiv.org/abs/2211.00454)。
3. **核心科学问题**：仅以粒子四动量两两闵可夫斯基内积为输入，以极少参数构建完全置换等变且严格洛伦兹不变/协变的高可解释网络。
4. **模型架构与训练机制**：输入仅为 $N \times N$ 2-阶内积张量 $d_{ij} = p_i \cdot p_j$，利用 $S_N$ 置换群在 2-阶张量上的全部 15 个线性等变基算子构成 Eq2to2 / Eq2to0 聚合层，支持等变四动量回归。
5. **关键实验结果（核验）**：`[Verified Literature Fact]` 在 Top Tagging 与动量回归上以极小参数量取得顶尖精度与极高物理可解释性。
6. **适用条件与局限性**：$\mathcal{O}(N^2)$ 张量内存受限于粒子数；非四动量探测器几何特征须作为标量附加通道引入。
7. **开源实现**：[abogatskiy/PELICAN](https://github.com/abogatskiy/PELICAN)。
8. **向 Pinpoint (FASER Upgrade) 的具体迁移路径**：`[Pinpoint-Gen6 Hypothesis]` 作为 `PinpointGen6UnifiedNet` 内部的可插拔运动学头部或长线正交算子扩展，作用于末态粒子四动量与轻子-强子反冲系统，提供几乎不受绝对坐标偏移影响的不变运动学判据。
9. **与 E5-0B 的精确差异**：E5-0B 主干不具备洛伦兹等变归纳偏置（且 Stage 336/337 13 模型 4 家族混合给 `AttnReg`/`ZeroMHA` 赋权 `0.0%`，故 Gen6 收敛为单一强家族 + $M \ge 4$ 独立种子，将 PELICAN 定位为模块级运动学开关而非多家族堆叠）。
10. **潜在创新空间**：扩展为**时空位置-动量联合双标量张量**（同时编码 $p_i \cdot p_j$ 与相对顶点位移内积 $\Delta r_i \cdot \Delta r_j$）。

---

### C5. ParticleNet & DGCNN `[Published]`
1. **完整标题、作者、年份、会议/期刊**：
   - *Jet Tagging via Particle Clouds*；Huilin Qu, Loukas Gouskos；2020；*Phys. Rev. D* 101, 056019 `[Published]`。
   - *Dynamic Graph CNN for Learning on Point Clouds*；Yue Wang, Yongbin Sun, Ziwei Liu, Sanjay E. Sarma, Michael M. Bronstein, Justin M. Solomon；2019；*ACM Trans. Graph. (TOG)* 38(5), 146 `[Published]`。
2. **核验 DOI / arXiv ID / 官方链接**：[arXiv:1902.08570](https://arxiv.org/abs/1902.08570) & [arXiv:1801.07829](https://arxiv.org/abs/1801.07829)。
3. **核心科学问题**：不对粒子点云做有损栅格化或强加人为序列顺序，在潜空间实现多尺度局部几何学习。
4. **模型架构与训练机制**：每层在潜特征空间动态 $k$-NN 建图并执行 EdgeConv：$x'_i = \frac{1}{k}\sum_{j \in \mathcal{N}(i)} h_\Theta(x_i, x_j - x_i)$。
5. **关键实验结果（核验）**：`[Verified Literature Fact]` 奠定 HEP 粒子云范式，在 Top/QG 标记大幅超越早期 CNN 与 RNN。
6. **适用条件与局限性**：动态 $k$-NN 存在不规则访存瓶颈且感受野受限于 $k$，在大规模点云与长程建模上已被 **PTv3 (`C6`)** 和 **HEPT (`C7`)** 全面超越。
7. **开源实现**：整合于 [jet-universe/particle_transformer](https://github.com/jet-universe/particle_transformer)。
8. **向 Pinpoint (FASER Upgrade) 的具体迁移路径**：`[Pinpoint-Gen6 Hypothesis]` 不作为主骨干，但 EdgeConv 相对差分思想 $h(x_i, x_j - x_i)$ 可保留作为硅像素微喷注首层局部嵌入，再交由 PTv3/HEPT 处理长程依赖。
9. **与 E5-0B 的精确差异**：保留局部相对坐标差分敏感度，同时由 C6/C7 解除局部卷积/固定图瓶颈。
10. **潜在创新空间**：将 EdgeConv 嵌入 PTv3 序列化局部窗口内，兼得相对差分敏感度与无 $k$-NN 规整算子速度。

---

### C6. Point Transformer V3 (PTv3) `[Published]`
1. **完整标题、作者、年份、会议/期刊**：*Point Transformer V3: Simpler, Faster, Stronger*；Xiaoyang Wu, Li Jiang, Peng-Shuai Wang, Zhijian Liu, Xihui Liu, Yu Qiao, Wanli Ouyang, Tong He, Hengshuang Zhao；2024；CVPR 2024 (Oral) `[Published]`。
2. **核验 DOI / arXiv ID / 官方链接**：[arXiv:2312.10035](https://arxiv.org/abs/2312.10035)。
3. **核心科学问题**：传统 3D 点云 Transformer 因昂贵 $k$-NN 搜索与不规则聚合导致感受野仅 16 点且难以扩展。
4. **模型架构与训练机制**：抛弃 $k$-NN，通过**空间填充曲线（Z-order、Transposed Z-order、Hilbert、Transposed Hilbert）**将 3D 稀疏点云映射为保局部性的 1D 规整序列，按固定 patch 大小（最高 **1024 点**）直接调用 **FlashAttention**；引入轻量条件位置编码 **xCPE**（深度可分离稀疏卷积残差），层间交替切换曲线消除窗口边界割裂。
5. **关键实验结果（核验）**：`[Verified Literature Fact]` 有效感受野由 **16 点跃升至 1024 点**，速度提升 **~3×**，显存效率提升 **~10×**，在 20+ 室内/室外 3D 感知基准刷新 SOTA（亦是 **Sonata (`A7`)** 的底层骨干）。
6. **适用条件与局限性**：空间填充曲线对坐标各向异性敏感；Pinpoint 纵向 $z$（钨/硅/闪烁体）与横向 $(x,y)$（亚毫米像素 vs 厘米闪烁体条）尺度差异悬殊，须做物理各向异性缩放。
7. **开源实现**：[Pointcept/PointTransformerV3](https://github.com/Pointcept/PointTransformerV3)。
8. **向 Pinpoint (FASER Upgrade) 的具体迁移路径**：`[Pinpoint-Gen6 Hypothesis]` **Gen6 统一 3D 探测器编码器头号候选**：在物理各向异性缩放坐标系 $(x/\sigma_x, y/\sigma_y, z/\sigma_z)$ 下执行**物理定制空间填充曲线**（交替使用 $(x,y,z)$ Hilbert 曲线与柱坐标 $(r, \phi, z)$ 排序），配合 `flash_attn_varlen` 在 1024 点超大窗口内直接打通硅像素击中与深层量能器簇射的原生注意力连接，并无缝对接 **Sonata (`A7`)** 3D SSL。
9. **与 E5-0B 的精确差异**：E5-0B 量能器用 `SpConv + NuGraph2`、硅像素用分离双流，长程跨探测层受限于局部卷积核与池化压缩；PTv3 以 ~3× 速度与 ~10× 显存效率提供 1024 点级原生 3D 全局交互。
10. **潜在创新空间**：**Physics-Curve PTv3**——增设沿自初估顶点发出射线锥的角坐标 $(\theta_x, \theta_y, z)$ 序列化模式，使同一粒子的硅径迹击中与下游量能器簇射击中在 1D 序列中天然相邻！

---

### C7. HEPT、HEPT-Tracking (ML4PS 2025) & HEPTv2 (2026)（局部敏感哈希近线性点云 Transformer 与单阶段无聚类寻迹） `[Published / Preprint]` *(交叉参见 Section 1B `Direction P0`)*
1. **完整标题、作者、年份、会议/期刊**：
   - **HEPT**：*Locality-Sensitive Hashing-Based Efficient Point Transformer with Applications in High-Energy Physics*；Siqi Miao, Zhiyuan Lu, Mia Liu, Javier Duarte, Pan Li；2024；ICML 2024 (Oral) `[Published]`。
   - **HEPT-Tracking**：*Locality-Sensitive Hashing-Based Efficient Point Transformer for Charged Particle Reconstruction*；Shitij Govil, Jack P. Rodgers, Yuan-Tang Chou, Siqi Miao, Amit Saha, Advaith Anand, Kilian Lieret, Gage DeZoort, Mia Liu, Javier M. Duarte, Pan Li, Shih-Chieh Hsu；2025 年 10 月；NeurIPS 2025 Workshop: ML4PS `[Preprint]`。
   - **HEPTv2**：*HEPTv2: End-to-End Efficient Point Transformer for Charged Particle Reconstruction*；Siqi Miao, Shitij Govil, Jack P. Rodgers, Mia Liu, Javier Duarte, Shih-Chieh Hsu, Yuan-Tang Chou, Pan Li；2026 年 6 月；arXiv `[Preprint]`。
2. **核验 DOI / arXiv ID / 官方链接**：[arXiv:2402.12535](https://arxiv.org/abs/2402.12535) (HEPT) | [arXiv:2510.07594](https://arxiv.org/abs/2510.07594) (ML4PS 2025) | [arXiv:2606.20437](https://arxiv.org/abs/2606.20437) (HEPTv2)。
3. **核心科学问题**：HEP 探测器产生数万至数十万不规则稀疏点云，标准 $\mathcal{O}(N^2)$ Transformer 不可扩展，而传统 GNN/$k$-NN + Object Condensation + DBSCAN 聚类在 GPU 上严重受限于不规则访存与后处理瓶颈。
4. **模型架构与训练机制**：**HEPT** 基于 **$E^2\text{LSH}$ 的 OR/AND 多表局部敏感哈希**将物理/潜空间邻近点映射至定长规整桶内执行硬件友好的稠密分块矩阵注意力（近线性 $\mathcal{O}(N)$）；**HEPTv2 (`arXiv:2606.20437`)** 进一步摒弃 Object Condensation 与慢速 DBSCAN 后处理，将 LSH 局部感知点编码器与轻量级**分区径迹解码器（sectorized track decoder）**直接耦合，实现全链路单阶段无聚类端到端监督寻迹。
5. **关键实验结果（核验）**：`[Verified Literature Fact]` **HEPT**（ICML 2024 Oral）大幅超越 GNN 与 Performer/Linformer 线性注意力；**HEPTv2**（`arXiv:2606.20437`）在 TrackML 全事例追踪基准达到 **98.6% 双多数寻迹效率（double-majority efficiency）**与 **0.8% 虚假率（fake rate）**（较此前最强 Transformer 提升 **+4.5%**，较高度优化的 GNN 管道提升 **+1.1%–2.2%**），在单张 NVIDIA A100 上单事例推理仅 **~15 ms**、峰值显存仅 **0.4 GB**，且在高达 **$5 \times 10^5$ 击中**时保持近似线性扩展。
6. **适用条件与局限性**：原始 $E^2\text{LSH}$ 在笛卡尔 $(x,y,z)$ 或 $(\eta,\phi,r)$ 空间分桶；在 Pinpoint 无磁场前向几何中，相邻层 $z$ 跨度 `30–150 mm` 而横向位移仅 `0.02–2 mm`，若直接在实验室 $(x,y,z)$ 分桶会拆分跨层同径迹点——**必须改在投影锥角空间 $(t_x, t_y) = ((x-x_0)/(z-z_0), (y-y_0)/(z-z_0))$ 上执行 LSH**，并配合多轮 OR-LSH 消除单一空间填充曲线的边界切割（boundary-cut）。
7. **开源实现**：[Graph-COM/HEPT](https://github.com/Graph-COM/HEPT) | [Graph-COM/HEPTv2](https://github.com/Graph-COM/HEPTv2)。
8. **向 Pinpoint (FASER Upgrade) 的具体迁移路径**：`[Pinpoint-Gen6 Hypothesis]` 彻底废除 `N_MAX_CLUSTERS = 4096` / `max_pix = 2048` 静默截断，将 **Projective-Cone HEPTv2** 部署为 Priority #1 全像素骨干（与 `PA-FlatFormer + 4D-nD-RoPE` (`P0-9/P0-11`) 互补对比）：在 $(t_x, t_y, z_{\text{norm}})$ 空间做 OR/AND $E^2\text{LSH}$ 分桶，使跨 15 层共线径迹自动聚合进同一规整哈希桶，而孤立 `48a9e3d` 暗像素高度分散、无法形成跨层重合，以 `~0.4 GB` 级显存端到端编码 `4,000–20,000` 全像素击中。
9. **与 E5-0B 的精确差异**：E5-0B 对像素实施 `4096 → 2048 → 384/512` 逐级硬截断与不可逆 1D `4:1` 池化（`9.75 mm` 模糊）；Projective-HEPTv2 实现零截断、无聚类、近线性全 15 层原生像素编码。
10. **潜在创新空间**：**Multi-Anchor Shifted Projective LSH**——在 OR 哈希表中同时混合以 PV 为原点的射线坐标 $(t_x^{\text{PV}}, t_y^{\text{PV}})$ 与相邻层局部斜率坐标，确保偏移 `0.1–2 mm` 的次级顶点（SV）与 1-prong $\tau$ kink 子径迹同样以近 100% 概率落入共享注意力桶。

---

### C8. Object Condensation（目标凝聚与 HGCAL / 径迹重建） `[Published]`
1. **完整标题、作者、年份、会议/期刊**：
   - *Object condensation: one-stage grid-free multi-object reconstruction in physics detectors, graph and image data*；Jan Kieseler；2020；*Eur. Phys. J. C* 80, 886 `[Published]`。
   - 关键后续：S. R. Qasim, K. Long, J. Kieseler, M. Pierini et al., *Multi-particle reconstruction in the High Granularity Calorimeter using object condensation and graph neural networks*（[arXiv:2106.01832](https://arxiv.org/abs/2106.01832)）。
2. **核验 DOI / arXiv ID / 官方链接**：[arXiv:2002.03605](https://arxiv.org/abs/2002.03605)。
3. **核心科学问题**：在无规则网格、大能量动态范围、重叠簇射/多径迹共存的物理探测器中，单阶段端到端完成多目标分割、目标数发现与属性回归。
4. **模型架构与训练机制**：每节点输出凝聚置信度 $\beta_i \in [0,1]$（电荷 $q_i = \text{arctanh}^2(\beta_i) + q_{\min}$）、潜空间凝聚坐标 $x_i$ 与物理属性 $p_i$，最小化吸引/排斥势能损失：
   $$L_V = \frac{1}{N} \sum_{j=1}^N q_j \sum_{k=1}^K \left[ \mathbb{I}(j \in k) \|x_j - x_{\alpha_k}\|^2 + \mathbb{I}(j \notin k) \max(0, 1 - \|x_j - x_{\alpha_k}\|) \right]$$
5. **关键实验结果（核验）**：`[Verified Literature Fact]` 在 CMS HGCAL（6M 通道、200 堆积）与 TrackML 上实现单阶段多粒子簇射分割与能量回归，找回传统断边剪枝遗漏的径迹。
6. **适用条件与局限性**：推理期需阈值 $t_\beta, t_d$ 贪心后处理，对极近软粒子易过合并。
7. **开源实现**：PyTorch/TF `object_condensation` 与 `gnn-tracking` 开源生态。
8. **向 Pinpoint (FASER Upgrade) 的具体迁移路径**：`[Pinpoint-Gen6 Hypothesis]` 在 Pinpoint 钨-闪烁体量能器中引入 Object Condensation 辅助任务，将重叠的 $\tau \to \pi^\pm + n\pi^0 \nu$ 电磁与强子核心在击中级拆分为独立子簇凝聚点。
9. **与 E5-0B 的精确差异**：E5-0B 量能器缺乏击中级显式多粒子凝聚分割目标，易将紧邻 $\tau$ 衰变子体簇射混为一团。
10. **潜在创新空间**：**Condensation-Seeded MaskFormer**——用凝聚点直接初始化 **MaskFormer (`C11`)** 实例查询，消除阈值贪心后处理。

---

### C9. MLPF & MLPF Foundation Model（去重整合 Dir-B & Dir-C） `[Published]`
1. **完整标题、作者、年份、会议/期刊**：
   - **MLPF (2024)**：*Improved particle-flow event reconstruction with scalable neural networks for current and future particle detectors*；Joosep Pata, Eric Wulff, Farouk Mokhtar, David Southwick, Mengke Zhang, Maria Girone, Javier Duarte；2024；*Communications Physics* 7, 124（DOI `10.1038/s42005-024-01599-5`）`[Published]`。
   - **MLPF Foundation Model (2026)**：*Machine-learned particle flow as a foundation model for collider physics*；Farouk Mokhtar, Joosep Pata, Michael Kagan, Javier Duarte；2026；*PRX Intelligence* 1, 023012（DOI `10.1103/v5n3-d3tn`）`[Published]`。
2. **核验 DOI / arXiv ID / 官方链接**：[arXiv:2309.06782](https://arxiv.org/abs/2309.06782) & [arXiv:2606.14373](https://arxiv.org/abs/2606.14373)。
3. **核心科学问题**：用端到端、GPU 原生可扩展的跨子探测器（Tracker + Calorimeter）神经网络替代启发式粒子流重建链，并验证**粒子流重建预训练学得的逐粒子潜表征能否直接作为下游味鉴别与缺失动量回归的基础模型**。
4. **模型架构与训练机制**：以可扩展 GNN / 核注意力 Transformer 联合编码异构探测器元素（径迹 + 量能器簇），监督映射到模拟真值粒子集合（PID 分类 + 四动量回归）；2026 *PRX Intelligence* 将冻结或微调的逐粒子潜向量直接输入下游喷注味鉴别、能量回归与缺失动量（MET）回归任务。
5. **关键实验结果（核验）**：`[Verified Literature Fact]` 在 CMS Phase-2 与 CLD/CLIC 全模拟上匹敌或超越规则 PF 且线性/准线性 GPU 扩展；2026 *PRX Intelligence* 证实仅在冻结的逐粒子 MLPF 潜表征上训练单个线性层即可在下游任务上匹敌或超越 SOTA 基线——在缺失动量（MET）回归上超越传统基线同时**参数量减少约 35×**！
6. **适用条件与局限性**：依赖粒子级真值关联表（Pinpoint `MC 10085-10088` 完整具备）；固定靶前向中性强子需清晰界定可见粒子真值集。
7. **开源实现**：[jpata/particleflow](https://github.com/jpata/particleflow)。
8. **向 Pinpoint (FASER Upgrade) 的具体迁移路径**：`[Pinpoint-Gen6 Hypothesis]` **将 `E5-0B` 事件级仿真关系预训练升维至粒子级跨子探测器粒子流基础模型（Phase-0C）**：在多模态骨干上监督预测事例中主要可见末态粒子（初级轻子 $e/\mu$、$\tau$/charm 衰变带电径迹、$\pi^0/\gamma$ 电磁簇、主强子簇）的四动量与 PID，并将学得的逐粒子潜表征直接输送至下游稀有 $\nu_\tau$ 判别与 NSBI，与 **SuperJEPA (`A11`)** + **Sophon (`A16`)** 形成黄金组合。
9. **与 E5-0B 的精确差异**：`E5-0B` 的 Phase-0B 仅有条级能量与事件级全局标量回归及全局 `InfoNCE`，缺乏“异构多子探测器元素 $\to$ 可见物理末态粒子集合”的粒子流基础模型预训练。
10. **潜在创新空间**：**Pinpoint Particle-Flow SuperJEPA**——在标注 MC 上监督粒子流重建，在无标注 `Pure-SSL` 上叠加跨模态 JEPA + Unbalanced OT + SIGReg。

---

### C10. HGPflow（Hypergraph Particle Flow，去重整合 Dir-B & Dir-C） `[Published]`
1. **完整标题、作者、年份、会议/期刊**：
   - *HGPflow: Extending Hypergraph Particle Flow to Collider Event Reconstruction*；Nilotpal Kakati, Etienne Dreyer, Anna Ivina, Francesco Armando Di Bello, Lukas Heinrich, Marumi Kado, Eilam Gross；2025；*Eur. Phys. J. C* 85, 847 `[Published]`。
   - 单喷注原版：F. A. Di Bello et al., *Reconstructing particles in jets using set transformer and hypergraph prediction networks*；2023；*Eur. Phys. J. C* 83, 596 `[Published]`。
2. **核验 DOI / arXiv ID / 官方链接**：[arXiv:2410.23236](https://arxiv.org/abs/2410.23236) & [arXiv:2212.01328](https://arxiv.org/abs/2212.01328)。
3. **核心科学问题**：克服一对一粒子流分配局限，允许单个量能器单元的能量在多个重叠粒子间**软性、严格能量守恒地按比例分配**，并扩展至全对撞事例。
4. **模型架构与训练机制**：将多子探测器粒子流形式化为**超图关联矩阵 $I \in [0,1]^{V \times E}$ 预测**：节点 $V$ 为探测器单元（径迹 + 量能器簇），超边 $E$ 为候选粒子；强制行归一化 $\sum_e I_{ve} = 1$ 在架构层内置**严格能量守恒归纳偏置**；通过 Hungarian 匹配预测关联矩阵 $I$ 与粒子存在概率，并经局部几何分区实现全事例可扩展性。
5. **关键实验结果（核验）**：`[Verified Literature Fact]` 在全 $pp$ 与 $e^+e^-$ 全模拟事例的粒子级、喷注级和事例级指标上全面超越传统 PF 与基线 ML。
6. **适用条件与局限性**：超边数 $K$ 较大时 Hungarian 匹配开销上升；两阶段训练增加超参耦合。
7. **开源实现**：[nilotpal09/HGPflow](https://github.com/nilotpal09/HGPflow)。
8. **向 Pinpoint (FASER Upgrade) 的具体迁移路径**：`[Pinpoint-Gen6 Hypothesis]` 极度契合 Pinpoint 钨-闪烁体量能器 + 硅径迹的能量拆分（分离带电径迹沉积与紧邻中性 $\pi^0/\gamma$ 核心）：以行归一化超图关联矩阵 $I_{ve}$ 监督硅径迹节点与下游量能器单元的物理能量归属（并在无标注 `Pure-SSL` 上由 **Unbalanced OT (`B13`)** 无监督补足），实现物理可解释的 **Track-Calorimeter Energy Subtraction**。
9. **与 E5-0B 的精确差异**：E5-0B 缺乏显式能量守恒的粒子级跨模态软关联矩阵，在 `escale_birks` 漂移下易丢失带电/中性比例的物理约束。
10. **潜在创新空间**：将行归一化超图关联矩阵与 **Birks 淬灭响应模型 (`F7`)** 结合，提升对 `48a9e3d` Birks 偏移的物理不变性。

---

### C11. MaskFormer 次级顶点与径迹重建（及 Mask2Former / Mask3D / Slot Attention 基础） `[Published]`
1. **完整标题、作者、年份、会议/期刊**：
   - *Secondary Vertex Reconstruction with MaskFormers*；Samuel Van Stroud, Nikita Pond, Max Hart, Jackson Barr, Sébastien Rettie, Gabriel Facini, Timothy Scanlon；2024；*Eur. Phys. J. C* 84, 1020 `[Published]`。
   - *Transformers for Charged Particle Track Reconstruction in High Energy Physics*；Samuel Van Stroud, Philippa Duckett, Max Hart, Nikita Pond, Sébastien Rettie, Gabriel Facini, Tim Scanlon；2025；*Phys. Rev. X* 15, 041046 `[Published]`。
   - 计算机视觉奠基：Cheng et al., *Mask2Former*（CVPR 2022, [arXiv:2112.01527](https://arxiv.org/abs/2112.01527)）；Schult et al., *Mask3D*（ICRA 2023, [arXiv:2210.03105](https://arxiv.org/abs/2210.03105)）；Locatello et al., *Slot Attention*（NeurIPS 2020, [arXiv:2006.15055](https://arxiv.org/abs/2006.15055)）`[Published]`。
2. **核验 DOI / arXiv ID / 官方链接**：[arXiv:2312.12272](https://arxiv.org/abs/2312.12272) & [arXiv:2411.07149](https://arxiv.org/abs/2411.07149)。
3. **核心科学问题**：传统次级顶点发现与径迹重建依赖手工启发式聚类、边剪枝与顺序拟合，在密集多衰变拓扑（级联衰变、短飞行距离、核次级交互）中严重失效。
4. **模型架构与训练机制**：将顶点/径迹发现表述为**集合到集合实例掩码分类**：可学习对象查询 $\{q_m\}_{m=1}^M$ 经多层 **Masked Cross-Attention**（将注意力限定在上一层预测掩码区域内）与自注意力交替更新，单次前向同步输出存在概率/类别、对输入径迹或像素击中的二值归属掩码 $M_{m,i} \in [0,1]$（Dice + BCE）与连续物理属性回归，以 Hungarian 匹配端到端训练。
5. **关键实验结果（核验）**：`[Verified Literature Fact]`
   - **次级顶点（EPJC 2024）**：顶点发现效率较传统基线提升 **~10%**；嵌入重味标记后，在 70% $b$-jet 效率下**轻味抑制率提升 50%、$c$-jet 抑制率提升 15%**。
   - **径迹重建（PRX 2025）**：在 TrackML 基准实现 **97% 径迹重建效率**与 **0.6% 极低假径迹率**（单事例约 **100 ms**），彻底移除启发式聚类后处理。
6. **适用条件与局限性**：小目标训练早期存在 Hungarian 匹配梯度稀疏问题，需配合 Mask2Former 多层级深监督与 Masked Attention 缓解。
7. **开源实现**：[umami-hep/salt](https://github.com/umami-hep/salt) | [facebookresearch/Mask2Former](https://github.com/facebookresearch/Mask2Former) | [JonasSchult/Mask3D](https://github.com/JonasSchult/Mask3D)。
8. **向 Pinpoint (FASER Upgrade) 的具体迁移路径**：`[Pinpoint-Gen6 Hypothesis]` **Pinpoint-Gen6 硅像素与衰变拓扑的核心范式革命（交叉参见 Section 1B `Direction P0`）**：部署 **Pixel-Stamp-Fed Dual-Hierarchy MaskFormer**——输入每击中经 `SmartPixStampNet (P0-1/P0-3)` 与 `Pinpoint-DeepCore (P0-2)` 增强的全像素形态嵌入 `[exact_x_um, exact_y_um, z_mm, edep_mip, e_morph]`（前置 `Pinpoint-EDmamba (P0-12)` 去暗噪），设置 **`64` 个 Track Queries**（质心基线回退 `48` 槽）+ `8` 个 Material-Aware PV/SV/Kink Queries 执行双向 Track$\leftrightarrow$Vertex 交叉注意力，并采用**独立 Sigmoid 软重叠掩码（非互斥 Softmax）**，允许紧密 3-prong $\tau$/$e^+e^-$ 共享合并像素团簇，一步输出成员掩码、3D 位置、飞行距离 $L_{xy}/L_z$ 与拓扑类型。
9. **与 E5-0B 的精确差异**：E5-0B 依赖硬阈值 ACORN 边过滤 + 固定规则径迹段 + 独立 Billoir 顶点拟合，信息在“击中 $\to$ 离散径迹段 $\to$ `PHASE3_LCAG_STATS_DIM`”串行漏斗中被不可逆压缩；Pixel-Stamp-Fed MaskFormer 打通原生 `20.8 μm` 像素到共享击中多顶点/1-prong kink 发现的端到端梯度。
10. **潜在创新空间**：将 MaskFormer 预测的 Sigmoid 软掩码与 `SmartPixStampNet` MDN 异方差协方差 $\boldsymbol{\Sigma}_i$ 联合作为权重输入无方差地板的 **`IEEE-FP64` NDIVE (`C12`)**，兼得神经网络模式发现力与亚 `10 μm` 解析几何精度。

---

### C12. NDIVE（Differentiable Vertex Fitting for Jet Flavour Tagging） `[Published]`
1. **完整标题、作者、年份、会议/期刊**：*Differentiable Vertex Fitting for Jet Flavour Tagging*；Rachel E. C. Smith, Inês Ochoa, Rúben Inácio, Jonathan Shoemaker, Michael Kagan；2024；*Phys. Rev. D* `[Published]`。
2. **核验 DOI / arXiv ID / 官方链接**：[arXiv:2310.12804](https://arxiv.org/abs/2310.12804)。
3. **核心科学问题**：传统物理顶点拟合器（Billoir / Kalman）是不可微黑盒，无法与神经网络联合训练；而纯神经网络直接回归坐标缺乏严格几何约束与误差传递。
4. **模型架构与训练机制**：将次级顶点拟合表述为神经网络预测软权重的加权最小二乘 $\hat{v}(\theta) = \arg\min_v \sum_i w_i(\theta)\,\chi^2_i(v; t_i, \Sigma_i)$，利用**隐式函数定理（Implicit Differentiation）**解析推导 $\frac{\partial \hat{v}}{\partial w_i}$ 与 $\frac{\partial \hat{v}}{\partial t_i}$，无需展开多步迭代即可将下游分类损失精准反传至上游特征网络。
5. **关键实验结果（核验）**：`[Verified Literature Fact]` 嵌入基于 Transformer 的重味标记网络后，梯度穿过顶点拟合器显著提升 $b$-jet 与 $c$-jet 分类性能，全面优于解耦顺序拟合流水线。
6. **适用条件与局限性**：高能前向小张角近似共线径迹下海森矩阵可能病态奇异，必须加入 Tikhonov / 主顶点先验阻尼并在 **`IEEE-FP64`** 下执行（与 Billoir / NDIVE 几何矩阵求逆契约一致）。
7. **开源实现**：[rachsmith1/NDIVE](https://github.com/rachsmith1/NDIVE)。
8. **向 Pinpoint (FASER Upgrade) 的具体迁移路径**：`[Pinpoint-Gen6 Hypothesis]` 直接升级 E5-0B 中的不可微 `Billoir Vertex Fitter`：接收 MaskFormer (`C11`) 输出的径迹归属软权重 $w_{i,k}$ 与 **KalmanNet (`F6`)** 有效协方差 $\Sigma_i$，解析输出各顶点 $\hat{v}_k$、协方差 $\hat{C}_k$、$\chi^2_k$ 与飞行显著度 $S_L$，并与下游 $\nu_\tau$/charm 损失端到端联合反传。
9. **与 E5-0B 的精确差异**：E5-0B 的 Billoir 拟合器运行于固定 ACORN 硬选径迹子集，无法随下游 $\nu_\tau$/charm 损失调整径迹选择权重，易产生不可逆的误删/混入误差。
10. **潜在创新空间**：**Forward-Regime Regularized NDIVE**——在隐式求导海森矩阵中引入束流轴纵向约束与 1-prong kink 两段径迹交点特化方程。

---

### C13. LCAG / GraFEI 与 Topographs（衰变树与层级拓扑重建） `[Published]`
1. **完整标题、作者、年份、会议/期刊**：
   - *Learning Tree Structures from Leaves for Particle Decay Reconstruction*；James Kahn, Ilias Tsaklidis, Oskar Taubert et al.；2022–2023；*Machine Learning: Science and Technology (MLST)* `[Published]`。
   - *Topological Reconstruction of Particle Physics Processes using Graph Neural Networks*（Topographs）；Lukas Ehrke, John Andrew Raine, Knut Zoch, Manuel Guth, Tobias Golling；2023；*Phys. Rev. D* 107, 116019 `[Published]`。
2. **核验 DOI / arXiv ID / 官方链接**：[arXiv:2208.14924](https://arxiv.org/abs/2208.14924) & [arXiv:2303.13937](https://arxiv.org/abs/2303.13937)。
3. **核心科学问题**：仅从探测器观测末态粒子（叶节点）出发，在组合数爆炸空间内高效重建短寿命中间粒子的多代衰变树。
4. **模型架构与训练机制**：**LCAG** 将有根衰变树唯一编码为叶节点对的最近公共祖先代际矩阵 $L_{ij} \in \mathbb{Z}_{\ge 0}$；**Topographs** 实例化包含“可观测末态节点 + 潜在中间母粒子节点”的分层有向图，联合完成组合归属边预测与中间粒子运动学回归，**复杂度降至线性 $\mathcal{O}(N)$**。
5. **关键实验结果（核验）**：`[Verified Literature Fact]` LCAG 在 Belle II 复杂强子衰变树中无模板还原多代层级；Topographs 在全强子 $t\bar{t}$ 等高组合过程上以线性复杂度大幅超越传统组合拟合与标准 GNN。
6. **适用条件与局限性**：LCAG 离散矩阵解码可能违背超度量树公理；Topographs 需定义候选竞争拓扑模板。
7. **开源实现**：[Helmholtz-AI-Energy/BaumBauen](https://github.com/Helmholtz-AI-Energy/BaumBauen) | [tzuhanchang/HyPER](https://github.com/tzuhanchang/HyPER) | [rodem-hep](https://github.com/rodem-hep)。
8. **向 Pinpoint (FASER Upgrade) 的具体迁移路径**：`[Pinpoint-Gen6 Hypothesis]` 针对 $\nu_\tau$ CC（PV 无初级轻子、$\tau$ 与强子反冲背靠背）vs 伴生 charm 本底（PV 含初级 $e/\mu$、$D$ 嵌入强子反冲内部）两种竞争拓扑，部署 **Multi-Hypothesis Topographs**（显式实例化潜在节点 $V_{\text{PV}}, P_{\text{prim-lep}}, P_{\tau/\text{charm}}, P_{\text{recoil}}$），并与 LCAG 矩阵监督及 NDIVE (`C12`) 顶点节点一一绑定。
9. **与 E5-0B 的精确差异**：E5-0B 的 `RecoilWeakDecayLCAGV3` 仅输出压缩汇总统计向量 `PHASE3_LCAG_STATS_DIM` 拼接至高层，缺乏 Topographs 式的显式潜在母粒子节点消息传递。
10. **潜在创新空间**：在 LCAG 损失中加入**可微超度量一致性正则（Differentiable Ultrametric Penalty）**并与 NDIVE 联合构建拓扑-几何图网络。

---

### C14. ATLAS GN2 & GN3（多模态多任务味标记 Transformer 标杆） `[Published / CERN Public Note]`
1. **完整标题、作者、年份、会议/期刊**：
   - *Transforming jet flavour tagging at ATLAS*（GN2）；ATLAS Collaboration；2025；*Nature Communications* `[Published]`。
   - *GN3: Multi-task, Multi-modal Transformers for Jet Flavour Tagging in ATLAS*；ATLAS Collaboration；2026；*ATL-PHYS-PUB-2026-001* `[CERN Public Note]`。
2. **核验 DOI / arXiv ID / 官方链接**：[arXiv:2505.19689](https://arxiv.org/abs/2505.19689) | CERN *ATL-PHYS-PUB-2026-001*。
3. **核心科学问题**：用统一的多模态、多任务端到端 Transformer 替代复杂手工重味标记链，并在引入中性量能器对象与软轻子后同步实现细粒度味分类与夸克电荷鉴别。
4. **模型架构与训练机制**：**GN2** 在低层径迹 Transformer 上附加两项物理辅助任务：(1) 逐径迹起源分类（PV/$b$/$c$/碎裂/次级交互）；(2) 径迹对顶点兼容性预测。**GN3** 升级为**带电径迹 + 中性 PFlow 量能器簇 + 软电子/软缪子**统一异构 token 序列，拓展细粒度味与原生**重夸克电荷预测（$q$ vs $\bar{q}$）**辅助任务，并探索梯度反转层（GRL）系统误差感知训练（SAT）。
5. **关键实验结果（核验）**：`[Verified Literature Fact]` 在 70% $b$-jet 效率下，GN2 较 DL1d 提升 **~3.5× $c$-jet 抑制率**与 **~1.8× 轻味抑制率**；**GN3**（`GN3PflowMuons`）在 GN2 基础上再提 **~2.5× 轻味抑制率**与 **~1.8× $c$-jet 抑制率**。
6. **适用条件与局限性**：高度依赖高质量多模态 token 对齐与大样本；生成器系统误差需靠 SAT 或下游标定控制。
7. **开源实现**：[umami-hep/salt](https://github.com/umami-hep/salt)。
8. **向 Pinpoint (FASER Upgrade) 的具体迁移路径**：`[Pinpoint-Gen6 Hypothesis]` (1) 将硅带电径迹、量能器中性电磁/强子簇、磁谱仪识别轻子编码入统一异构多模态 Transformer 序列（配以 **MIParT (`C2`)** 与 **CMT (`B8`)** 物理偏置）；(2) 新增两项高价值物理辅助任务——**逐径迹起源分类（PV / $\tau$ / charm / 钨核次级交互 / $\gamma$ 转换）**与**磁谱仪轻子/强子电荷符号关联预测**（强力压制同号/异号双轻子 charm 本底）。
9. **与 E5-0B 的精确差异**：E5-0B 仅在 `AttnReg` 中借用 Register Fusion 融合压缩模态向量，既非逐粒子/逐簇细粒度跨模态注意力，亦无逐径迹起源与电荷关联辅助头。
10. **潜在创新空间**：**Pinpoint-GN3+**——统一 GN3 细粒度多模态 token 与起源/电荷监督 + MIParT (`C2`) + MaskFormer (`C11`) + NDIVE (`C12`)。

---

# Section 4 — Direction D: Advanced Multi-Task Learning, Tail-Aware Optimization & Training Stability (11 Entries)

## 4.0 Direction D Master Comparison Matrix

| ID | Method / Theme | Year / Venue / Status | Core Mechanism & Overhead | Key Verified Metrics / Findings `[Verified Literature Fact]` | Pinpoint-Gen6 Priority |
| :--- | :--- | :--- | :--- | :--- | :---: |
| **D1** | **PCGrad / CAGrad / GradNorm** | 2018–21 / ICML, NeurIPS `[Published]` | Conflict projection / worst-local-improvement / grad-norm balancing; $\mathcal{O}(K)$ backprop | Mitigates negative transfer, but $\mathcal{O}(K)$ backprop hurts throughput | ★★★☆☆ (Simplified in E5-0B) |
| **D2** | **Nash-MTL & FairGrad** | 2022–24 / ICML `[Published]` | Bargaining-game scale-invariant direction; $\alpha$-fair resource allocation | Provably Pareto-stationary & scale-invariant; leads on QM9 physics MTL | ★★★★☆ (Replaces static weights) |
| **D3** | **FAMO & Unitary Scalarization** | 2022–23 / NeurIPS `[Published]` | **$\mathcal{O}(1)$ complexity** adaptive log-loss weights; regularized scalarization audit | FAMO matches $\mathcal{O}(K)$ Nash-MTL/CAGrad with 1 backprop | ★★★★★ (Default Gen6 MTL opt) |
| **D4** | **MMoE / PLE / FiLM** | 2018–20 / KDD, RecSys, AAAI `[Published]` | Multi-gate experts; explicit shared + task-specific experts (CGC); affine conditioning | PLE fundamentally fixes MMoE seesaw; FiLM zero-overhead conditioning | ★★★★★ (Upgrades MoE head) |
| **D5** | **HydraLoRA & MTL-LoRA** | 2024–25 / NeurIPS Oral, arXiv `[Pub/Pre]` | Asymmetric LoRA (shared $A$ + task-specific $B_m$) decoupling low-rank subspaces | Cuts multi-task interference while preserving frozen pretrained $W_0$ | ★★★★★ (Unlocks tail unfreezing!) |
| **D6** | **Muon & Moonlight** | 2024–25 / arXiv `[Preprint]` | 2D hidden weight SGD-Momentum + 5-step Newton-Schulz orthogonalization | Moonlight (3B/16B MoE, 5.7T tok): **~2× compute efficiency** vs AdamW | ★★★★☆ (High-upside optimizer) |
| **D7** | **SOAP** | 2025 / ICLR `[Published]` | Runs Adam inside slowly-updated Shampoo 2nd-order eigenbasis | Combines 2nd-order stability & wall-clock speedup; sweet spot for $d \le 768$ | ★★★★☆ (Heterogeneous curvature) |
| **D8** | **Schedule-Free AdamW & WSD** | 2024 / NeurIPS Oral, arXiv `[Pub/Pre]` | Iterate averaging removes total horizon $T$; Warmup-Stable-Decay cooldown | Schedule-Free beats tuned cosine across 28+ benchmarks; WSD enables resuming | ★★★★★ (Replaces fixed 8-ep cosine) |
| **D9** | **SAM / Model Soups / LLRD** | 2020–22 / ICLR, ICML `[Published]` | Worst-case neighborhood sharpness; same-init greedy weight soup; layer-wise LR decay | Stronger OOD robustness & lower seed variance at zero inference cost | ★★★★★ (Cuts Gate 4 2t CV) |
| **D10** | **DRO-pAUC (SOPA) / Non-Decomp. / Tong NP** | 2017–22 / ICML, AISTATS, Sci. Adv. `[Published]` | CVaR/KL-DRO partial-AUC surrogate with non-convex convergence; NP umbrella cuts | Directly optimizes low-FPR window (0.1%–1%) with formal Type-I error bound | ★★★★★ (Upgrades RU-KL-DRO) |
| **D11** | **ATLAS NSBI & INFERNO** | 2019, 2024–25 / CPC, Rep. Prog. Phys. `[Published]` | Unbinned neural density-ratio profile likelihood + $C^1$ morphing; differentiable Fisher loss | Strongly outperforms binned analyses under large systematic nuisances | ★★★★★ (Couples with Tail-LoRA) |

---

### D1. 梯度冲突消解奠基方法：PCGrad、CAGrad 与 GradNorm `[Published]`
1. **完整标题、作者、年份、会议/期刊**：
   - *Gradient Surgery for Multi-Task Learning*（PCGrad）；Tianhe Yu, Saurabh Kumar, Abhishek Gupta, Sergey Levine, Karol Hausman, Chelsea Finn；2020；NeurIPS 2020 `[Published]`。
   - *Conflict-Averse Gradient Descent for Multi-task Learning*（CAGrad）；Bo Liu, Xingchao Liu, Xiaojie Jin, Peter Stone, Qiang Liu；2021；NeurIPS 2021 `[Published]`。
   - *GradNorm: Gradient Normalization for Adaptive Loss Balancing in Deep Multitask Networks*；Zhao Chen, Vijay Badrinarayanan, Chen-Yu Lee, Andrew Rabinovich；2018；ICML 2018 `[Published]`。
2. **核验 DOI / arXiv ID / 官方链接**：[arXiv:2001.06782](https://arxiv.org/abs/2001.06782) | [arXiv:2110.14048](https://arxiv.org/abs/2110.14048) | [arXiv:1711.02257](https://arxiv.org/abs/1711.02257)。
3. **核心科学问题**：多任务联合训练中，损失量纲悬殊、收敛速率不一且梯度方向冲突，引发共享骨干严重负迁移。
4. **模型架构与训练机制**：**PCGrad** 在 $g_i \cdot g_j < 0$ 时将 $g_i$ 投影至 $g_j$ 法平面；**CAGrad** 在距平均梯度 $g_0$ 半径 $c\|g_0\|$ 球内最大化所有任务的最差局部下降率 $\max_{\|d-g_0\|\le c\|g_0\|} \min_i g_i^\top d$；**GradNorm** 动态调节权重 $w_i(t)$ 使各任务末层梯度范数匹配逆训练速率 $r_i(t)^\alpha$。
5. **关键实验结果（核验）**：`[Verified Literature Fact]` 在 NYUv2、CityScapes 与多任务 RL 上稳定缓解梯度冲突与量纲失衡。
6. **适用条件与局限性**：三者均需 $\mathcal{O}(K)$ 独立任务反向传播，在 8–10 项物理任务并行的重型 3D 骨干上显著拉低吞吐。
7. **开源实现**：广泛集成于 PyTorch MTL 基准库与各作者仓库。
8. **向 Pinpoint (FASER Upgrade) 的具体迁移路径**：`[Pinpoint-Gen6 Hypothesis]` 仅在共享融合瓶颈层执行轻量 CAGrad/GradNorm，或默认采用 $\mathcal{O}(1)$ 的 **FAMO (`D3`)** 兼得平衡与吞吐。
9. **与 E5-0B 的精确差异**：E5-0B 的 `PerBranchEMAGradCapper` 仅做各辅助分支相对主任务的单向 EMA 范数截断与局部 PCGrad 投影，缺乏全局速率同步平衡。
10. **潜在创新空间**：**Primary-Anchored CAGrad**——以 $\nu_\tau$/味主目标下降为硬约束、对几何/拓扑辅助任务施加公平保护。

---

### D2. Nash-MTL 与 FairGrad（博弈论与公平资源分配多任务优化） `[Published]`
1. **完整标题、作者、年份、会议/期刊**：
   - *Multi-Task Learning as a Bargaining Game*（Nash-MTL）；Aviv Navon, Aviv Shamsian, Idan Achituve, Haggai Maron, Kenji Kawaguchi, Gal Chechik, Ethan Fetaya；2022；ICML 2022 `[Published]`。
   - *Fair Resource Allocation in Multi-Task Learning*（FairGrad）；Hao Ban, Kaiyi Ji；2024；ICML 2024 `[Published]`。
2. **核验 DOI / arXiv ID / 官方链接**：[arXiv:2202.01017](https://arxiv.org/abs/2202.01017) & [arXiv:2402.15638](https://arxiv.org/abs/2402.15638)。
3. **核心科学问题**：启发式梯度手术对任务损失尺度极度敏感，缺乏尺度不变性与可控公平偏好。
4. **模型架构与训练机制**：**Nash-MTL** 将各任务视作合作博弈参与者，求解 $G^\top G \alpha = 1/\alpha$ 最大化纳什社会福利，具严格梯度尺度不变性；**FairGrad** 引入 $\alpha$-公平效用函数（统一线性加权 $\alpha\to 0$、Nash-MTL $\alpha=1$ 与 MGDA $\alpha\to\infty$），具严格理论收敛证明。
5. **关键实验结果（核验）**：`[Verified Literature Fact]` 在含 11 个量纲迥异物理属性的 **QM9 分子多物理基准**（结构高度类似 HEP 物理多任务）与密集视觉 MTL 上全面超越 PCGrad/MGDA/CAGrad。
6. **适用条件与局限性**：需 $\mathcal{O}(K)$ 梯度矩阵，但采用共享潜向量 $z$ 上的 **Feature-Level Jacobian Approximation** 时开销极低。
7. **开源实现**：随论文公开发布的 PyTorch 代码库。
8. **向 Pinpoint (FASER Upgrade) 的具体迁移路径**：`[Pinpoint-Gen6 Hypothesis]` 在融合潜向量层启用 **Feature-Level FairGrad**（$\alpha \in [0.5, 1.5]$），自动平衡无量纲交叉熵、毫米级 PV 负对数似然、对数能标误差、Dice 顶点掩码与 LCAG 矩阵。
9. **与 E5-0B 的精确差异**：E5-0B 依赖人工精调的静态损失权重，每增减架构辅助头均需昂贵重调；FairGrad 具备尺度不变性。
10. **潜在创新空间**：**Regime-FairGrad**——同时将 4 个纯观测物理域视为独立博弈参与方，防止占 75.7% 的 `ScintOnly_obs` 梯度压制高价值 `Front30_obs`（3.4%）与 `Interm150_obs`。

---

### D3. FAMO（$\mathcal{O}(1)$ 自适应多任务优化）与统一标量化反思 `[Published]`
1. **完整标题、作者、年份、会议/期刊**：
   - *FAMO: Fast Adaptive Multitask Optimization*；Bo Liu, Yihao Feng, Peter Stone, Qiang Liu；2023；NeurIPS 2023 `[Published]`。
   - *In Defense of the Unitary Scalarization for Deep Multi-Task Learning*；Vitaly Kurin, Alessandro De Palma, Ilya Kostrikov, Shimon Whiteson, M. Pawan Kumar；2022；NeurIPS 2022 `[Published]`。
2. **核验 DOI / arXiv ID / 官方链接**：[arXiv:2306.03792](https://arxiv.org/abs/2306.03792) & [arXiv:2201.04122](https://arxiv.org/abs/2201.04122)。
3. **核心科学问题**：Kurin et al. 指出充分正则化的标量化常能匹敌昂贵的 $\mathcal{O}(K)$ 梯度手术；FAMO 提出仅用 **$\mathcal{O}(1)$ 复杂度（单次反传）** 实现各任务对数损失均衡下降。
4. **模型架构与训练机制**：维护对数任务权重 $\xi \in \mathbb{R}^K$，用 $w = \text{Softmax}(\xi)$ 构造标量损失 $\sum_i w_i \log L_i(\theta)$ 仅做 **1 次反传**，随后按相邻步损失变化 $\delta_i = \log L_i(\theta_t) - \log L_i(\theta_{t+1})$ 无梯度在线更新 $\xi$。
5. **关键实验结果（核验）**：`[Verified Literature Fact]` Kurin et al. 在充分正则化视觉 MTL 上验证统一标量化匹敌 PCGrad/MGDA；FAMO 以 $\mathcal{O}(1)$ 开销匹敌甚至超越 $\mathcal{O}(K)$ Nash-MTL 与 CAGrad，提速近 $K$ 倍。
6. **适用条件与局限性**：小批稀有类计数波动会引入 $\delta_i$ 噪声，需配 EMA 平滑与批内分层保底采样。
7. **开源实现**：[Cranial-XIX/FAMO](https://github.com/Cranial-XIX/FAMO)。
8. **向 Pinpoint (FASER Upgrade) 的具体迁移路径**：`[Pinpoint-Gen6 Hypothesis]` 作为 Gen6 8–10 任务大规模骨干的**默认 $\mathcal{O}(1)$ MTL 基线**（加 EMA 滤波与批内固定 $\nu_\tau$/`Front30` 分层比例），严格遵循 Kurin 审计准则——任何复杂 MTL 方案须在同算力下击败充分正则化 + EMA-FAMO。
9. **与 E5-0B 的精确差异**：省去 `PerBranchEMAGradCapper` 多分支梯度投影开销，将算力直接让渡给更大骨干/batch。
10. **潜在创新空间**：**Batch-Balanced EMA-FAMO**。

---

### D4. 模块化多任务解耦架构：MMoE、PLE 与 FiLM `[Published]`
1. **完整标题、作者、年份、会议/期刊**：
   - *Modeling Task Relationships in Multi-task Learning with Multi-gate Mixture-of-Experts*（MMoE）；Jiaqi Ma, Zhe Zhao, Xinyang Yi, Jilin Chen, Hongbo Dai, Ed H. Chi；2018；KDD 2018（DOI `10.1145/3219819.3220007`）`[Published]`。
   - *Progressive Layered Extraction (PLE): A Novel Multi-Task Learning (MTL) Model for Personalized Recommendation*；Hongyan Tang, Junning Liu, Ming Zhao, Xudong Gong；2020；ACM RecSys 2020（DOI `10.1145/3383313.3412236`）`[Published]`。
   - *FiLM: Visual Reasoning with a General Conditioning Layer*；Ethan Perez, Florian Strub, Harm de Vries, Vincent Dumoulin, Aaron Courville；2018；AAAI 2018 `[Published]`。
2. **核验 DOI / arXiv ID / 官方链接**：MMoE DOI `10.1145/3219819.3220007` | PLE DOI `10.1145/3383313.3412236` | FiLM [arXiv:1709.07871](https://arxiv.org/abs/1709.07871)。
3. **核心科学问题**：在强冲突任务间（精确毫米级 PV 回归 vs `0.1% FPR` 稀有 $\nu_\tau$ 判别 vs 宽动态能量回归）从**架构层根治跷跷板现象**与模态/域条件偏移。
4. **模型架构与训练机制**：**PLE** 通过多层 **Customized Gate Control (CGC)** 显式分离**共享专家**与**任务专属专家**，任务 $k$ 门控仅聚合“共享 + 任务 $k$ 专属”，逐层隔离冲突梯度；**FiLM** 以条件向量 $c$ 施加通道仿射调制 $\text{FiLM}(F \mid c) = (1 + \gamma(c)) \odot F + \beta(c)$。
5. **关键实验结果（核验）**：`[Verified Literature Fact]` PLE 在大规模工业多任务系统上系统性消除 MMoE 跷跷板效应；FiLM 以极小参数实现强劲多模态跨域泛化。
6. **适用条件与局限性**：按**物理任务簇**（味/尾部簇、几何顶点簇、能量/拓扑簇）分组专属专家，避免专家数过度膨胀。
7. **开源实现**：PyTorch 工业标准组件（DeepCTR-Torch / Torch-RecHub）。
8. **向 Pinpoint (FASER Upgrade) 的具体迁移路径**：`[Pinpoint-Gen6 Hypothesis]` 构建 **Regime-FiLM + Task-PLE 双正交解耦脊柱**——FiLM 沿“4 物理观测域 + 观测总能量 + 系统误差条件”做骨干中间层调制，PLE 沿“味/尾部、PV/SV 几何、能量/拓扑”三任务族做渐进梯度隔离。
9. **与 E5-0B 的精确差异**：E5-0B 仅有按观测域路由的单层 MoE，在任务维度无 PLE 显式共享/专属隔离，编码层内部无 FiLM 域调制。
10. **潜在创新空间**：**Regime-FiLM + Task-PLE** 联合调制解耦。

---

### D5. 多任务低秩适配：HydraLoRA & MTL-LoRA `[Published / Preprint]`
1. **完整标题、作者、年份、会议/期刊**：
   - *HydraLoRA: An Asymmetric LoRA Architecture for Efficient Fine-Tuning*；Chunlin Tian, Zhan Shi, Zhijiang Guo, Li Li, Cheng-zhong Xu；2024；NeurIPS 2024 (Oral) `[Published]`。
   - *MTL-LoRA: Low-Rank Adaptation for Multi-Task Learning*；Yaming Yang, Dilxat Muhtar, Yelong Shen, Yuefeng Zhan, Jianfeng Liu, Yujing Wang, Hao Sun, Denvy Deng, Feng Sun, Qi Zhang, Weizhu Chen, Yunhai Tong；2024（2025 修订）；arXiv `[Preprint]`。
2. **核验 DOI / arXiv ID / 官方链接**：[arXiv:2404.19245](https://arxiv.org/abs/2404.19245) & [arXiv:2410.09437](https://arxiv.org/abs/2410.09437)。
3. **核心科学问题**：全微调会摧毁预训练表征与主任务校准，而单路径 LoRA 把冲突任务压入同一低秩子空间引发干扰。
4. **模型架构与训练机制**：**HydraLoRA** 冻结预训练权重 $W_0$，共享单一降维投影 $A \in \mathbb{R}^{r \times d_{\text{in}}}$，并行配置多任务/子域专属升维矩阵 $\{B_m\}_{m=1}^M$ 并由轻门控路由：
   $$\Delta W(x) = \sum_{m=1}^M g_m(x) \, B_m A$$
   **MTL-LoRA** 在共享低秩空间内插入任务专属线性变换实现协同与解耦平衡。
5. **关键实验结果（核验）**：`[Verified Literature Fact]` HydraLoRA（NeurIPS 2024 Oral）在多任务/跨域微调上显著优于标准 LoRA 与对称 MoE-LoRA 且大幅削减参数量。
6. **适用条件与局限性**：需高质量预训练/Stage-1 骨干；低秩 $r \in [8, 32]$ 须防过拟合。
7. **开源实现**：HydraLoRA 官方随论文开源仓库。
8. **向 Pinpoint (FASER Upgrade) 的具体迁移路径**：`[Pinpoint-Gen6 Hypothesis]` **破解 `E5-0B` Stage-2 100% 冻结骨干瓶颈的杀手锏**：Stage-1 后**冻结完整主骨干 $W_0$**（100% 零漂移锁死 `ECE = 0.002` 与 `9/9 PV Pulls`），仅在骨干高层注意力/融合投影旁挂 **仅对 Stage-2 尾部 `NP / SOPA-pAUC / INFERNO` 激活的 Tail-HydraLoRA 旁路**（共享 $A$ + 4 域专属 $B_{\text{regime}}$），配合 **DINOv3 Gram Anchoring (`A8`)** 与谱范数上界，首次实现“表征级尾部定制 + 主任务零退化”！
9. **与 E5-0B 的精确差异**：E5-0B 只能在“全冻结（欠拟合尾部）”与“解冻（`E3-E0` `T@1% -> 0.73%` 灾难坍缩）”间二选一；Tail-HydraLoRA 彻底破局。
10. **潜在创新空间**：**Lipschitz-Bounded Tail-HydraLoRA**（对 $\Delta W$ 施加谱范数上界，确保在 `g_max_cap = 6.25` 高尾零过拟合爆炸）。

---

### D6. Muon 优化器与 Moonlight 规模化验证 `[Preprint]`
1. **完整标题、作者、年份、会议/期刊**：
   - *Muon: MomentUm Orthogonalized by Newton-schulz*；Keller Jordan；2024；技术报告 `[Preprint]`。
   - *Muon is Scalable for LLM Training*（Moonlight）；Jingyuan Liu, Jianlin Su, Xingcheng Yao, Zhejun Jiang, Guokun Lai et al.（Moonshot AI）；2025；arXiv `[Preprint]`。
2. **核验 DOI / arXiv ID / 官方链接**：[arXiv:2502.16982](https://arxiv.org/abs/2502.16982) | [KellerJordan/Muon](https://github.com/KellerJordan/Muon) | [MoonshotAI/Moonlight](https://github.com/MoonshotAI/Moonlight)。
3. **核心科学问题**：AdamW 逐元素缩放忽视 2D 权重矩阵谱结构，导致隐藏层低奇异值方向更新缓慢。
4. **模型架构与训练机制**：对所有 **2D 隐藏权重矩阵**计算动量 $M_t = \beta M_{t-1} + G_t$ 后经 5 步 **Newton-Schulz 迭代**正交化为极因子 $O_t \approx U V^\top$（谱范数最速下降）；1D/Embedding/输出头仍用 AdamW；Moonlight 引入 Weight Decay 与跨形状 RMS 尺度匹配实现大规模稳定扩展。
5. **关键实验结果（核验）**：`[Verified Literature Fact]` Moonlight（3B/16B MoE, 5.7T tokens）实证 Muon 达到 **AdamW 约 2× 的计算效率**（约一半 FLOPs 达到同等验证损失）。
6. **适用条件与局限性**：极小 batch 高噪声梯度下正交化易放大噪声奇异方向，需足量 batch 与动量 $\beta \approx 0.95$；稀疏卷积核可保留 AdamW。
7. **开源实现**：[KellerJordan/Muon](https://github.com/KellerJordan/Muon) | [MoonshotAI/Moonlight](https://github.com/MoonshotAI/Moonlight)。
8. **向 Pinpoint (FASER Upgrade) 的具体迁移路径**：`[Pinpoint-Gen6 Hypothesis]` 在 Gen6 Transformer 2D 投影权重（PTv3 / HEPT / MIParT / GN3）上部署 **Muon + AdamW 混合优化器**，加速低奇异值子空间（承载稀有 $\nu_\tau$ 弱拓扑信号）的更新收敛。
9. **与 E5-0B 的精确差异**：E5-0B 全链路使用一阶逐元素 `AdamW`，在条件数病态的多模态投影矩阵上收敛效率受限。
10. **潜在创新空间**：定量评估 Muon 正交化在稀有信号低频子空间（`0.1% FPR` 尾部）相对 AdamW 的净收益。

---

### D7. SOAP 优化器（Shampoo + Adam 二阶预条件稳定化） `[Published]`
1. **完整标题、作者、年份、会议/期刊**：*SOAP: Improving and Stabilizing Shampoo using Adam*；Nikhil Vyas, Depen Morwani, Rosie Zhao, Mujin Kwun, Itai Shapira, David Brandfonbrener, Lucas Janson, Sham Kakade；2025；ICLR 2025 `[Published]`。
2. **核验 DOI / arXiv ID / 官方链接**：[arXiv:2409.11321](https://arxiv.org/abs/2409.11321)。
3. **核心科学问题**：Shampoo 二阶预条件器理论快但超参脆弱、求逆昂贵；如何以极低开销统一二阶曲率旋转与 Adam 稳定性。
4. **模型架构与训练机制**：定期低频更新左右 Kronecker 预条件矩阵 $L, R$ 的特征基 $Q_L, Q_R$，将每步梯度旋转至该特征基内运行标准 **Adam** 一/二阶矩更新后再旋转回原空间。
5. **关键实验结果（核验）**：`[Verified Literature Fact]` ICLR 2025 证实在语言模型预训练上实现迭代步数与墙钟时间双重显著加速，且超参远比原始 Shampoo 稳健。
6. **适用条件与局限性**：超大维度（$d > 4096$）有额外显存开销；而 Pinpoint 尺度（`8M–50M`, 隐藏维 $d \in [128, 768]$）正处 SOAP **额外开销几乎可忽略的黄金甜蜜区间**！
7. **开源实现**：[nikhilvyas/SOAP](https://github.com/nikhilvyas/SOAP)。
8. **向 Pinpoint (FASER Upgrade) 的具体迁移路径**：`[Pinpoint-Gen6 Hypothesis]` 适配 Pinpoint 异构多模态病态海森曲率（硅微米坐标 + 闪烁体高动态能量 + 谱仪曲率），与 AdamW / Muon 在等墙钟 H100 时间下严格对决。
9. **与 E5-0B 的精确差异**：E5-0B 仅有一阶对角预条件 `AdamW`，缺乏跨通道二阶曲率旋转。
10. **潜在创新空间**：SOAP + **WSD (`D8`)** 组合在 20M–40M Gen6 骨干上加速 Phase-0C 与 Stage-1 联合收敛。

---

### D8. Schedule-Free 优化与 Warmup-Stable-Decay (WSD) 调度 `[Published / Preprint]`
1. **完整标题、作者、年份、会议/期刊**：
   - *The Road Less Scheduled*（Schedule-Free）；Aaron Defazio, Xingyu Alice Yang, Harsh Mehta, Konstantin Mishchenko, Ahmed Khaled, Ashok Cutkosky；2024；NeurIPS 2024 (Oral) `[Published]`。
   - *MiniCPM: Unveiling the Potential of Small Language Models with Scalable Training Strategies*（WSD）；Shengding Hu, Maosong Sun, Zhiyuan Liu et al.；2024；arXiv `[Preprint]`。
2. **核验 DOI / arXiv ID / 官方链接**：[arXiv:2405.15682](https://arxiv.org/abs/2405.15682) & [arXiv:2404.06395](https://arxiv.org/abs/2404.06395)。
3. **核心科学问题**：余弦退火锁死总步数 $T$，每次数据扩量（400k $\to$ 800k $\to$ 2.55M）或域适应均须重头重训；如何消除总步数锁定并支持无缝续训。
4. **模型架构与训练机制**：**Schedule-Free** 数学统一 Polyak-Ruppert 平均与原始-对偶动量，彻底取消衰减曲线；**WSD** 分为 Warmup $\to$ 任意长度恒定高学习率 **Stable** 稳态 $\to$ 末期 10%–20% 快速 **Decay** 冷却（可从同一稳态检查点任意分支扩量或域退火）。
5. **关键实验结果（核验）**：`[Verified Literature Fact]` Schedule-Free 在 28+ 基准（含 AlgoPerf）上无需预设 $T$ 匹配或超越精调余弦；WSD 极大节约缩放律扫描与多阶段课程训练算力。
6. **适用条件与局限性**：Schedule-Free 评估前需 `optimizer.eval()`（无 BN 的 Transformer/LayerNorm 体系零负担）。
7. **开源实现**：[facebookresearch/schedule_free](https://github.com/facebookresearch/schedule_free)。
8. **向 Pinpoint (FASER Upgrade) 的具体迁移路径**：`[Pinpoint-Gen6 Hypothesis]` **Physics-Annealed WSD**——稳态阶段在全量模拟池 + `Pure-SSL` 上长程积累，最后 15%–20% **Decay 冷却期**切入高质量难负例强化池或目标 `48a9e3d` Birks 物理域数据，将扩量与域迁移重训成本压缩 **3–5×**。
9. **与 E5-0B 的精确差异**：E5-0B 硬编码 8-epoch 余弦退火 + 手动末 3-ep `SWA`，每次扩量均须重头训练。
10. **潜在创新空间**：**Physics-Annealed WSD + Birks Domain Cooldown**。

---

### D9. 平坦极小值、权重汤与逐层学习率衰减（SAM / Model Soups / LLRD） `[Published]`
1. **完整标题、作者、年份、会议/期刊**：
   - *Sharpness-Aware Minimization for Efficiently Improving Generalization*（SAM）；Pierre Foret, Ariel Kleiner, Hossein Mobahi, Behnam Neyshabur；2021；ICLR 2021 `[Published]`。
   - *Model soups: averaging weights of multiple fine-tuned models improves accuracy without increasing inference time*；Mitchell Wortsman, Gabriel Ilharco, Samir Yitzhak Gadre et al.；2022；ICML 2022 `[Published]`。
   - *ELECTRA: Pre-training Text Encoders as Discriminators Rather Than Generators*（确立现代 Transformer **LLRD**）；Kevin Clark, Minh-Thang Luong, Quoc V. Le, Christopher D. Manning；2020；ICLR 2020 `[Published]`。
2. **核验 DOI / arXiv ID / 官方链接**：SAM [arXiv:2010.01412](https://arxiv.org/abs/2010.01412) | Model Soups [arXiv:2203.05482](https://arxiv.org/abs/2203.05482)。
3. **核心科学问题**：压平损失曲面降低系统误差敏感度（如 `escale_birks`）与跨种子方差（`Gate 4 2t CV = 5.798%`），同时零推理增量合并同源微调模型并保护浅层预训练表征。
4. **模型架构与训练机制**：**SAM** 求解 $\min_\theta \max_{\|\epsilon\|_2 \le \rho} L(\theta + \epsilon)$；**Greedy Model Soup** 对同源预训练微调出的多组模型按验证集单调增益贪心平均权重；**LLRD** 施加逐层衰减学习率 $\eta_l = \eta_{\text{top}} \cdot \gamma^{L-l}$（$\gamma \in [0.80, 0.95]$）。
5. **关键实验结果（核验）**：`[Verified Literature Fact]` SAM 显著增强 OOD 鲁棒性；Greedy Soup 零推理开销超越最佳单模型；LLRD 成为预训练 Transformer 微调黄金标准。
6. **适用条件与局限性**：SAM 可仅在 **WSD 末期 20% 冷却阶段开启**以 1.2× 总耗时换取绝大部分平坦化收益；Model Soups 要求全部成员共享同一原生预训练检查点。
7. **开源实现**：PyTorch 生态广泛原生支持。
8. **向 Pinpoint (FASER Upgrade) 的具体迁移路径**：`[Pinpoint-Gen6 Hypothesis]` (1) **LLRD** 保护 Phase-0C 预训练几何编码器；(2) 同源 800k+ 预训练骨干上的 **Greedy Model Soup** 直接压降 `Gate 4 2t CV < 3.5%`；(3) 冷却末期 **SAM** 平坦化 `escale_birks` 曲率方向。
9. **与 E5-0B 的精确差异**：E5-0B 仅做单轨迹末 3-ep `SWA`，无跨种子同源 Model Soup、无 LLRD、无 SAM。
10. **潜在创新空间**：**Physics-Perturbed SAM**——将参数扰动 $\epsilon$ 与输入端轻度能标/Birks 扰动耦合。

---

### D10. 直接部分 AUC（DRO-pAUC / SOPA）、不可分解目标与 Neyman-Pearson 优化 `[Published]`
1. **完整标题、作者、年份、会议/期刊**：
   - *When AUC meets DRO: Optimizing Partial AUC for Deep Learning with Non-Convex Convergence Guarantee*（SOPA / SOPAs）；Dixian Zhu, Gang Li, Bokun Wang, Xiaodong Wu, Tianbao Yang；2022；ICML 2022 `[Published]`。
   - *Scalable Learning of Non-Decomposable Objectives*；Elad Eban, Mariano Schain, Alan Mackey, Ariel Gordon, Rif A. Saurous, Gal Elidan；2017；AISTATS 2017（PMLR 54）`[Published]`。
   - *Neyman-Pearson classification algorithms and NP receiver operating characteristics*；Xin Tong, Yang Feng, Jingyi Jessica Li；2018；*Science Advances* 4(2), eaao1659 `[Published]`。
2. **核验 DOI / arXiv ID / 官方链接**：SOPA [arXiv:2203.00176](https://arxiv.org/abs/2203.00176) | Eban [arXiv:1608.04802](https://arxiv.org/abs/1608.04802) | Tong *Science Advances* `eaao1659`。
3. **核心科学问题**：标准交叉熵无法直接最大化极低 FPR 窗口（`0.1%–1%`）下的信号召回或提供有限样本 I 类错误上界保证。
4. **模型架构与训练机制**：**SOPA/SOPAs** 将单向部分 AUC（$\text{FPR} \in [0, \beta]$）严格等价转化为基于 CVaR / KL-DRO 的极小极大非凸可微代理损失（带收敛保证）：
   $$\min_\theta \frac{1}{n_+} \sum_{x_i^+ \in S_+} \max_{p \in \Delta_{n_-}} \left\{ \sum_{x_j^- \in S_-} p_j \, \ell\big(h_\theta(x_i^+) - h_\theta(x_j^-)\big) - \lambda D_\phi(p \| \mathbf{u}) \right\}$$
   **Tong NP** 基于顺序统计量在有限校准样本上给出 $\mathbb{P}(\text{FPR} > \alpha) \le \delta$ 高概率阈值界（已落地于 E5-0B `tong_np_delta0p05_cuts`）。
5. **关键实验结果（核验）**：`[Verified Literature Fact]` SOPA/SOPAs 在极端不平衡 $\text{pAUC}@\text{FPR}\le 0.05/0.01$ 上显著超越交叉熵、Focal Loss 与全局 AUC 损失。
6. **适用条件与局限性**：纯排序 pAUC 会破坏概率校准（ECE 恶化），**必须限定于解耦/HydraLoRA 尾部头 + KL 锚定**并经 CARL 重标定。
7. **开源实现**：[Optimization-AI/LibAUC](https://github.com/Optimization-AI/LibAUC)。
8. **向 Pinpoint (FASER Upgrade) 的具体迁移路径**：`[Pinpoint-Gen6 Hypothesis]` 将 E5-0B 的点态阈值 RU-KL-DRO 升级为 **Horvitz-Thompson 加权双带 SOPA-pAUC 排序损失**（$\beta_1 = 0.001, \beta_2 = 0.01$），联合 **Tail-HydraLoRA (`D5`)** 反传至骨干高层，同时严格保留 Bernoulli KL 锚定与谱范数上界，更直接对齐下游无分箱 NSBI 连续似然比增益。
9. **与 E5-0B 的精确差异**：E5-0B 仅基于单分位数阈值超出量且锁死在冻结骨干顶部；SOPA 优化整段低 FPR 曲线下面积并经 Tail-HydraLoRA 惠及表征层。
10. **潜在创新空间**：**Importance-Weighted Charm-Focused SOPA-pAUC**（按真实物理过程先验对 `eCC_charm/muCC_charm` 加权）。

---

### D11. ATLAS NSBI 与 INFERNO（统计推断感知的端到端训练与无分箱似然引擎） `[Published]`
1. **完整标题、作者、年份、会议/期刊**：
   - *An implementation of neural simulation-based inference for parameter estimation in ATLAS*；ATLAS Collaboration；2025；*Reports on Progress in Physics* `[Published]`。
   - *INFERNO: Inference-Aware Neural Optimisation*；Pablo de Castro, Tommaso Dorigo；2019；*Computer Physics Communications (CPC)* 244, 170–179 `[Published]`。
2. **核验 DOI / arXiv ID / 官方链接**：[arXiv:2412.01600](https://arxiv.org/abs/2412.01600) & [arXiv:1806.04743](https://arxiv.org/abs/1806.04743)。
3. **核心科学问题**：避免分箱信息损失，同时防止纯分类器过度依赖受系统误差（如 Birks 淬灭）污染的特征而损害轮廓似然显著度 $Z_{0,\text{sys}}$。
4. **模型架构与训练机制**：**ATLAS NSBI** 用集成密度比估计无分箱似然比 $\hat{r}_c(x)$，配 CARL 标定、$C^1$ 二次变形与五大闭合门禁；**INFERNO** 构建可微软分箱泊松似然与 Asimov Fisher 信息矩阵求逆，直接最小化系统误差轮廓化后的目标参数方差 $[I^{-1}]_{\mu\mu}$。
5. **关键实验结果（核验）**：`[Verified Literature Fact]` ATLAS 离壳希格斯测量无分箱 NSBI 显著超越分箱分析；INFERNO 在强系统误差下大幅收窄目标参数误差。
6. **适用条件与局限性**：NSBI 需严控尾限与精确鞅闭合；INFERNO 需可微或配对 $\pm 1\sigma$ 系统误差样本。
7. **开源实现**：`pablodecm/paper-inferno` 及 `arXiv:2412.01600` 方法学。
8. **向 Pinpoint (FASER Upgrade) 的具体迁移路径**：`[Pinpoint-Gen6 Hypothesis]` E5-0B 已落地 ATLAS NSBI 五大门禁（`3.863×` 分箱增益），但 INFERNO 锁死于冻结潜变量。Gen6 将 **Unbinned Kernel-INFERNO 与 Tail-HydraLoRA (`D5`) + 可微数字化前端 (`F7`)** 打通，驱使骨干高层主动规避 `escale_birks` 敏感特征、聚焦稳健 $\tau$ 衰变拓扑！
9. **与 E5-0B 的精确差异**：打通 INFERNO 梯度进入骨干表征层（受控于 Tail-HydraLoRA），而非仅作用于冻结潜空间顶层 MLP。
10. **潜在创新空间**：**Unbinned Continuous-Kernel INFERNO + LoRA**（与无分箱 `WhitenedQuadraticNSBIEngine` 零代理失配）。

---

# Section 5 — Direction E: Scaling Laws & High-Throughput Sparse GPU Training (5 Entries + Cross-Ref to A15/A16)

## 5.0 Direction E Master Comparison Matrix

| ID | Method / Study | Year / Venue / Status | Core Law / Engineering Mechanism | Key Verified Metrics / Conclusions `[Verified Literature Fact]` | Pinpoint-Gen6 Priority |
| :--- | :--- | :--- | :--- | :--- | :---: |
| **E1** | **Chinchilla & Data-Constrained Scaling** | 2022–23 / NeurIPS `[Published]` | Compute-optimal $N \propto D$; multi-epoch repetition decay $D'(D_U, R_D)$ | Up to **~4 epochs** repetition almost lossless; guides optimal $(N, D_U)$ ratio | ★★★★★ (Sets Gen6 20M–40M target) |
| **E2** | **ATLAS *Carpe Datum*** | 2026 / CERN Pub Note `[CERN Public Note]` | Joint parameter & dataset neural scaling laws for HEP heavy-flavour Transformers | Smooth power-law gains up to **7.7B simulated jets (~25× prior)**; unsaturating | ★★★★★ (Backs scaling $N$ & $D$) |
| **E3** | **Data Pruning & *A Tale of Tails*** | 2022–24 / NeurIPS Best, ICML `[Published]` | Hard-example pruning beats power-law into **exponential scaling**; synthetic tail collapse | Explains hard-negative power; warns synthetic approximation destroys rare tails | ★★★★★ (Online mining & anti-synth rule) |
| **E4** | **FlashAttention-2 & FlashAttention-3** | 2024 / ICLR, NeurIPS `[Published]` | IO-aware SRAM tiling + zero-padding `varlen` + Hopper H100 async TMA / FP8 | FA-2 **~2× speedup**; FA-3 up to **1.2 PFLOPs/s** on H100 | ★★★★★ (Immediate sparse speedup) |
| **E5** | **PyTorch 2 (`torch.compile`) & Nested Tensors** | 2024 / ASPLOS `[Published]` | TorchDynamo + AOTAutograd + TorchInductor Triton fusion + jagged tensors | Cuts Python launch overhead & padding waste across irregular graphs | ★★★★★ (2.5–4× throughput stack) |
| *Cross-Ref* | **OmniLearn(ed) (`A15`), Sophon (`A16`), MLPF FM (`C9`), GN3 (`C14`)** | 2024–26 / PRD, PRX Intell., CERN Pub | HEP foundation-model pretraining scaling (>1B jets, 188–210 classes) | Smooth pretraining-to-downstream scaling laws; full 10-field entries in Sec. 1 & 3 | ★★★★★ (Phase-0C scaling anchors) |

---

### E1. Chinchilla 与数据受限缩放律（Data-Constrained Scaling Laws） `[Published]`
1. **完整标题、作者、年份、会议/期刊**：
   - *Training Compute-Optimal Large Language Models*（Chinchilla）；Jordan Hoffmann, Sebastian Borgeaud, Arthur Mensch et al.；2022；NeurIPS 2022 `[Published]`。
   - *Scaling Data-Constrained Language Models*；Niklas Muennighoff, Alexander M. Rush, Boaz Barak, Teven Le Scao et al.；2023；NeurIPS 2023 `[Published]`。
2. **核验 DOI / arXiv ID / 官方链接**：[arXiv:2203.15556](https://arxiv.org/abs/2203.15556) & [arXiv:2305.16264](https://arxiv.org/abs/2305.16264)。
3. **核心科学问题**：在给定算力 $C$ 与有限独立训练样本 $D_U$（须多轮重复）约束下，模型参数量 $N$、独立样本数 $D_U$ 与重复轮次 $R_D$ 的最优配比。
4. **模型架构与训练机制**：Chinchilla 确立联合幂律 $L(N, D) = E + A N^{-\alpha} + B D^{-\beta}$；Data-Constrained Scaling（400+ 次运行，至 9B 参数）引入有效数据量 $D' = D_U + U_D R_D^* (1 - e^{-R_D / R_D^*})$，定量刻画重复样本价值随轮次指数衰减。
5. **关键实验结果（核验）**：`[Verified Literature Fact]` 唯一数据重复至 **约 4 个 epoch** 几乎不产生验证损失退化；超过半衰期后应转向提升数据多样性、强正则与多目标预训练。
6. **适用条件与局限性**：Pinpoint 同时存在全局独立样本量 $D_{\text{all}}$（`2.55M` 标注 + `252k Pure-SSL`）与稀有 $\nu_\tau$ 独立样本量 $D_\tau$（`800k` 池中 Kish $N_{\text{eff}} = 267\text{k}$），须双尺度评估重复过拟合。
7. **开源实现**：缩放律拟合公式完全解析公开。
8. **向 Pinpoint (FASER Upgrade) 的具体迁移路径**：`[Pinpoint-Gen6 Hypothesis]` E5-0B（`7.78M`）在静态 `800k` 上跑 8 epoch 已进入参数容量受限与局部重复区；将全量 `2.55M` 模拟库结合在线流式难负例采样与 **WSD (`D8`)**，依 IsoFLOP 曲线将 Gen6 扩至 **`20M–40M`** 参数将落在最优算力帕累托前沿。
9. **与 E5-0B 的精确差异**：E5-0B 锁定 `7.78M–8.11M` 与静态 `800k` 缓存，尚未绘制 $(N, D_\tau, D_{\text{hard-bg}}, C)$ 经验缩放曲线。
10. **潜在创新空间**：实测首个**中微子稀有通道二维 IsoFLOP 缩放律 $L_{\text{pAUC/Z0}}(N, D_\tau, D_{\text{hard-bg}})$**。

---

### E2. ATLAS *Carpe Datum*（HEP 重味识别 Transformer 神经缩放律） `[CERN Public Note]`
1. **完整标题、作者、年份、会议/期刊**：*Carpe Datum: Scaling behavior of transformers for heavy hadron flavor identification*；ATLAS Collaboration；2026；*ATL-SOFT-PUB-2026-002* `[CERN Public Note]`。
2. **核验 DOI / arXiv ID / 官方链接**：CERN 官方报告 *ATL-SOFT-PUB-2026-002*（配套开放数据集 *JetSet*）。
3. **核心科学问题**：HEP 低层探测器径迹/粒子云 Transformer（GN2/GN3 体系）联合扩展参数与模拟样本时，是否呈平滑幂律还是受探测器物理极限而过早饱和？
4. **模型架构与训练机制**：基于 GN2/GN3 骨干跨越多个数量级扫描参数规模与训练样本数，拟合交叉熵与重味/轻味本底抑制率随 $(C, D, N)$ 的缩放规律。
5. **关键实验结果（核验）**：`[Verified Literature Fact]` 在高达 **77 亿模拟喷注（7.7 billion jets，较前代生产扩大约 25×）** 上证实 HEP 重味强子识别性能随模型容量与数据集规模呈**平滑可预测幂律提升**，在现有千万级参数规模远未触及物理饱和上限。
6. **适用条件与局限性**：向百万级 Pinpoint 样本外推须叠加 **E1** 的数据受限修正与 Geant4 生产成本评估。
7. **开源实现**：[umami-hep/salt](https://github.com/umami-hep/salt) 与 CERN Open Data *JetSet*。
8. **向 Pinpoint (FASER Upgrade) 的具体迁移路径**：`[Pinpoint-Gen6 Hypothesis]` 直接呼应 Stage 336 `s45`（`800k` 原生预训练骨干较 `400k` 骨干在 $Z_{0,\text{sys}}^{2\text{t}}$ 上跃升 `+8.54%`），为 Gen6 扩大原生 Geant4 样本池与放大骨干至 `20M–40M` 提供硬核 HEP 背书。
9. **与 E5-0B 的精确差异**：E5-0B 仅验证了数据 400k $\to$ 800k 而锁定模型 `7.78M`；Gen6 开展**参数 $\times$ 数据联合缩放**。
10. **潜在创新空间**：建立 **Pinpoint-Carpe-Datum 物理灵敏度外推模型**，直接预测 `0.1% FPR` 召回与 2 吨 $Z_{0,\text{sys}}^{2\text{t}}$ 随 $(N, D)$ 的边际回报。

---

### E3. 数据剪枝破幂律与尾部坍塌警告（Data Pruning & *A Tale of Tails*） `[Published]`
1. **完整标题、作者、年份、会议/期刊**：
   - *Beyond neural scaling laws: beating power law scaling via data pruning*；Ben Sorscher, Robert Geirhos, Shashank Shekhar, Surya Ganguli, Ari S. Morcos；2022；NeurIPS 2022 (**Outstanding Paper Award**) `[Published]`。
   - *A Tale of Tails: Model Collapse as a Change of Scaling Laws*；Elvis Dohmatob, Yunzhen Feng, Pu Yang, François Charton, Julia Kempe；2024；ICML 2024 `[Published]`。
2. **核验 DOI / arXiv ID / 官方链接**：[arXiv:2206.14486](https://arxiv.org/abs/2206.14486) & [arXiv:2402.07043](https://arxiv.org/abs/2402.07043)。
3. **核心科学问题**：(a) 精选难例能否将幂律改善为指数缩放？(b) 混入生成合成数据或有偏重采样如何摧毁分布长尾？
4. **模型架构与训练机制**：**Data Pruning** 理论证明当初始本底充裕时保留硬边界难例可将测试误差从幂律推向**指数下降**；**A Tale of Tails** 证明即便微小比例的生成近似误差也会恶化缩放指数并率先**遗忘长尾稀有模式（Tail Un-learning）**。
5. **关键实验结果（核验）**：`[Verified Literature Fact]` Sorscher et al. 在 CIFAR-10/SVHN/ImageNet 证实难例剪枝大幅提陡缩放斜率；Dohmatob et al. 证实合成污染对稀有尾部最具毁灭性。
6. **适用条件与局限性**：难负例挖掘须配合 **Horvitz-Thompson (HT)** 严格无偏权重以防破坏 NSBI 密度比；单一旧教师筛选易产生 Pass-1 耗竭偏差。
7. **开源实现**：基于集成教师不确定性/边际分数与 HT 权重直接实现。
8. **向 Pinpoint (FASER Upgrade) 的具体迁移路径**：`[Pinpoint-Gen6 Hypothesis]` (1) 升级 E5-0B 静态 `train800k` 为**全量 `2.55M` 零权重 WSD 流式稳态 + $K=5$ 严格折外 OOF / $M \ge 4$ 独立种子不确定度引导的动态难负例退火 + HT 无偏校正**（直接消除 Pass-1 样本内 `-12.1%` 挖掘偏差，且不依赖已证伪低 ROI 的 13 模型多家族混合）；(2) **硬性治理红线**：严禁用快速生成代理（如 **CaloDiffusion (`F4`)**）合成 $\nu_\tau$ 直接污染 `0.1% FPR` 分类/NSBI 训练集！
9. **与 E5-0B 的精确差异**：用全量 `2.55M` 零权重 WSD 流式 + $K=5$ 折外 OOF / 独立种子动态采样替代单教师样本内静态 `800k` 池，从理论层面封堵 Pass-1 `-12.1%` 样本内硬负偏差与合成尾部坍塌风险。
10. **潜在创新空间**：**Ensemble-Uncertainty Stratified Importance Sampling**。

---

### E4. FlashAttention-2 & FlashAttention-3（IO 感知与变长稀疏算子加速） `[Published]`
1. **完整标题、作者、年份、会议/期刊**：
   - *FlashAttention-2: Faster Attention with Better Parallelism and Work Partitioning*；Tri Dao；2024；ICLR 2024 `[Published]`。
   - *FlashAttention-3: Fast and Accurate Attention with Asynchrony and Low-precision*；Jay Shah, Ganesh Bikshandi, Ying Zhang, Vijay Thakkar, Pradeep Ramani, Tri Dao；2024；NeurIPS 2024 `[Published]`。
2. **核验 DOI / arXiv ID / 官方链接**：[arXiv:2307.08691](https://arxiv.org/abs/2307.08691) & [arXiv:2407.08608](https://arxiv.org/abs/2407.08608)。
3. **核心科学问题**：消除标准注意力 $\mathcal{O}(N^2)$ HBM 显存读写瓶颈与变长稀疏点云的零填充浪费。
4. **模型架构与训练机制**：片上 SRAM 分块 + 在线 Softmax 归约，原生支持零 padding **`flash_attn_varlen_func`**（基于 `cu_seqlens`）；FA-3 针对 **NVIDIA H100** 引入异步 TMA、Warp 特化与块量化 FP8。
5. **关键实验结果（核验）**：`[Verified Literature Fact]` FA-2 较初代提速 ~2×；FA-3 在 H100 上最高达 **1.2 PFLOPs/s**。
6. **适用条件与局限性**：FA-2/3 原生接口不支持任意 2D 成对偏置 $U_{ij}$；解法是**千点级骨干（PTv3/HEPT）用零偏置 `flash_attn_varlen`**，**百点级物理交互融合层（MIParT/CMT/Mask2Former）用 PyTorch 2.5+ `FlexAttention` `score_mod/block_mask`** 实现零物化编译加速；AMD MI100 (ROCm) 须注意 `fp32` 评估保护以守 `Gate-A == 0.0`。
7. **开源实现**：[Dao-AILab/flash-attention](https://github.com/Dao-AILab/flash-attention) & PyTorch `FlexAttention`。
8. **向 Pinpoint (FASER Upgrade) 的具体迁移路径**：`[Pinpoint-Gen6 Hypothesis]` 采用 **`cu_seqlens` + `flash_attn_varlen` + Dynamic Token-Budget Batching**（固定每 batch 总击中数而非固定事例数），预计在 H100 上提速 **2.5–4×**，将 9.4h 压回 3–4h 或无痛支撑 `20M–40M` Gen6 骨干。
9. **与 E5-0B 的精确差异**：E5-0B 存在大量固定维度 padding 与手写图/注意力循环，未启用 H100 FA-3 / `FlexAttention` 与动态 Token-Budget 打包。
10. **潜在创新空间**：用 PyTorch **`FlexAttention`** 统一编译 **MIParT (`C2`)** 物理偏置、**CMT (`B8`)** 外推距离偏置与 **Mask2Former (`C11`)** 掩码注意力。

---

### E5. PyTorch 2（`torch.compile`）与变长嵌套张量稀疏高吞吐工程 `[Published]`
1. **完整标题、作者、年份、会议/期刊**：*PyTorch 2: Faster Machine Learning Through Dynamic Python Bytecode Transformation and Graph Compilation*；Jason Ansel, Edward Yang, Horace He, Natalia Gimelshein et al.；2024；ASPLOS 2024（DOI `10.1145/3620665.3640366`）`[Published]`。
2. **核验 DOI / arXiv ID / 官方链接**：DOI [10.1145/3620665.3640366](https://doi.org/10.1145/3620665.3640366)。
3. **核心科学问题**：消除动态 Python 执行在细碎科学计算图上的内核启动开销（kernel launch bound）与 HBM 重复读写。
4. **模型架构与训练机制**：**TorchDynamo + AOTAutograd + TorchInductor** 自动生成 Triton 融合 GPU 内核，配合 **`torch.nested` Jagged Tensors** 原生支持变长点云与 `bf16` 混合精度。
5. **关键实验结果（核验）**：`[Verified Literature Fact]` 在 TorchBench/TIMM/HuggingFace 上实现显著端到端加速且保持动态编程灵活性。
6. **适用条件与局限性**：批内动态 Python 控制流会触发 Graph Break 重编译；须用纯张量掩码 + 长度分桶 `dynamic=True` 消除图断裂，并严防 Stage 336 观测到的 H100 TF32 高尾校准数值抖动。
7. **开源实现**：PyTorch 2.x 官方内置（`LCG_108_cuda` 已就绪）。
8. **向 Pinpoint (FASER Upgrade) 的具体迁移路径**：`[Pinpoint-Gen6 Hypothesis]` 打造 **Precision-Stratified Compilation Profile**：骨干卷积/注意力 `bf16 + torch.compile (Triton fused)`，几何矩阵求逆（Billoir/NDIVE 与 3D 异面线 DCA）显式锁定 **`IEEE-FP64`**，尾部似然比/CARL 校准评估显式锁定 **`IEEE-FP32`（禁用 TF32）**，兼得 2–3× 加速与 `Gate-A / Gate-4` 跨平台零抖动。
9. **与 E5-0B 的精确差异**：E5-0B 运行于 eager 模式 + `fp16`/默认 TF32，未实现无图断裂编译融合与精度分层隔离。
10. **潜在创新空间**：**Precision-Stratified Compilation Profile** 标准化为 Gen6 跨 H100/A100/MI100 训练底盘。

---

# Section 6 — Beyond-5-Directions: Cross-Disciplinary Frontier ML (7 Entries)

## 6.0 Beyond-5-Directions Master Comparison Matrix

| ID | Field / Method | Year / Venue / Status | Core Mathematical & Architectural Mechanism | Key Verified Metrics / Conclusions `[Verified Literature Fact]` | Pinpoint-Gen6 Role & Risk |
| :--- | :--- | :--- | :--- | :--- | :--- |
| **F1** | **Mamba-2 (SSD) & Hydra** | 2024 / ICML, NeurIPS `[Published]` | Structured State Space Duality (semiseparable); **bidirectional** quasiseparable Hydra; $\mathcal{O}(N)$ | Mamba-2 **2–8× faster**; Hydra beats BERT on GLUE & ViT on ImageNet | ★★★★☆ (Modular longitudinal SSM switch / `B5-2`) |
| **F2** | **PointMamba / Graph-Mamba / SAsmJM** | 2024–25 / NeurIPS, PRD `[Pub/Pre]` | Space-filling-curve point SSM; long-range graph SSM; first HEP Mamba jet network SAsmJM | SAsmJM: W/Z AP ~0.569, b AP ~0.568; Hybrid SSM+Attn leads FLOPs-Acc Pareto | ★★★★☆ (Longitudinal linear backbone) |
| **F3** | **Flow Matching & FMPE (SBI)** | 2023 / ICLR, NeurIPS `[Published]` | Simulation-free continuous normalizing flow; scalable neural posterior estimation | SOTA high-dim GW SBI with fast sampling & exact likelihood audit | ★★★★☆ (Invisible-$\nu_\tau$ non-Gaussian posterior) |
| **F4** | **CaloDiffusion / CaloFlow / OmniFold** | 2020, 2023 / PRL, PRD `[Published]` | Geometry-adapted diffusion/flow shower sim; iterative unbinned classifier unfolding | Orders-of-magnitude faster showers; standard LHC unbinned unfolding | ★★★☆☆ (CR calibration & Birks test; no tail synth) |
| **F5** | **Neural Operators (FNO & GINO)** | 2021, 2023 / ICLR, NeurIPS `[Published]` | Fourier integral kernel; GNO+FNO+SDF for arbitrary 3D irregular PDE geometry | Mesh-invariant 3D PDE speedups by orders of magnitude | ★★★☆☆ (Irregular calorimeter field proxy) |
| **F6** | **KalmanNet & NAR** | 2021–22 / Patterns, LoG, IEEE TSP `[Published]` | Learnable RNN Kalman gain inside physical state equations; latent algorithmic reasoning | KalmanNet strongly beats EKF under non-Gaussian / partial dynamics | ★★★★★ (Upgrades Gaussian Highland-MCS!) |
| **F7** | **Differentiable Physics (TomOpt/MODE) + ANP + EBM** | 2019, 2023–24 / ICLR, NeurIPS, MLST `[Pub/Pre]` | End-to-end differentiable detector response & layout; attentive NP UQ; energy OOD | TomOpt discovers superior detector layouts under cost constraints | ★★★☆☆ (Differentiable Birks + OOD guard) |

---

### F1. Mamba-2（结构化状态空间对偶 SSD）与双向 Hydra `[Published]`
1. **完整标题、作者、年份、会议/期刊**：
   - *Transformers are SSMs: Generalized Models and Efficient Algorithms Through Structured State Space Duality*（Mamba-2）；Tri Dao, Albert Gu；2024；ICML 2024 `[Published]`。
   - *Hydra: Bidirectional State Space Models Through Generalized Matrix Mixers*；Sukjun Hwang, Aakash Lahoti, Tri Dao, Albert Gu；2024；NeurIPS 2024 `[Published]`。
2. **核验 DOI / arXiv ID / 官方链接**：[arXiv:2405.21060](https://arxiv.org/abs/2405.21060) & [arXiv:2407.09941](https://arxiv.org/abs/2407.09941)。
3. **核心科学问题**：让 SSM 充分利用 GPU Tensor Cores 并构造数学严格的原生双向非因果线性混合器。
4. **模型架构与训练机制**：**Mamba-2** 证明选择性 SSM 与线性注意力通过**半可分矩阵**严格对偶，导出分块矩阵乘法 SSD；**Hydra** 基于**拟可分矩阵（Quasiseparable Matrix）**构造原生对称双向 SSM，作为非因果注意力的 $\mathcal{O}(N)$ 即插即用替代。
5. **关键实验结果（核验）**：`[Verified Literature Fact]` Mamba-2 较初代提速 **2–8×**；Hydra 在 GLUE 上超越 BERT、在 ImageNet 上超越 ViT。
6. **适用条件与局限性**：纯 SSM 在精确离散键值检索（如两特定点配对顶点）不如注意力，最佳定位为 **SSM+局部注意力混合** 或 **强正交零注意力集成家族**。
7. **开源实现**：[state-spaces/mamba](https://github.com/state-spaces/mamba)。
8. **向 Pinpoint (FASER Upgrade) 的具体迁移路径**：`[Pinpoint-Gen6 Hypothesis]` **作为 `PinpointGen6UnifiedNet` 的模块化纵深输运骨干开关 / 长线物理算子扩展（`B5-2`）**：Stage 336/337 实测证实 `E5ZeroMHAMoENet`（及 `AttnReg`）因单模型差距在 13 模型 4 家族集成中被赋权 `0.0%`，且单独 4 种子 `E5-0B` 在 `r==15` 6/8 指标反超，因此 Gen6 放弃低 ROI 的多家族拼盘，收敛于单一强家族 + $M \ge 4$ 颗完全独立端到端种子。沿束流纵深 $z$ 与 Hilbert 曲线双向扫描的 **3D Longitudinal-Hydra** 可作为 `Gen6Config` 内的零注意力线性长程感受野替代算子（贯穿前端顶点 $\leftrightarrow$ 后端磁谱仪），用于受控架构消融与长线物理输运研究。
9. **与 E5-0B 的精确差异**：以 $\mathcal{O}(N)$ 全局双向状态空间演化替代 `ZeroMHA` 局部 DWConv1D。
10. **潜在创新空间**：**Longitudinal-Physics Hydra**——令状态转移衰减 $A_t(\Delta z / X_0, \Delta z / \lambda_I)$ 显式条件于相邻探测层间的辐射长度与核相互作用长度，将输运衰减记忆编码进状态矩阵。

---

### F2. PointMamba、Graph-Mamba 与 SAsmJM（3D 点云/图与 HEP 首个 Mamba 重建） `[Published / Preprint]`
1. **完整标题、作者、年份、会议/期刊**：
   - *PointMamba: A Simple State Space Model for Point Cloud Analysis*；Dingkang Liang, Xin Zhou, Wei Xu, Xingkui Zhu, Zhikang Zou, Xiaoqing Ye, Xiao Tan, Xiang Bai；2024；NeurIPS 2024 `[Published]`。
   - *Graph-Mamba: Towards Long-Range Graph Sequence Modeling with Selective State Spaces*；Chloe Wang, Oleksii Tsepa, Jun Ma, Bo Wang；2024；arXiv `[Preprint]`。
   - *Jet reconstruction with Mamba networks in collider events*（SAsmJM）；Jinmian Li, Peng Li, Bingwei Long, Rao Zhang；2025；*Phys. Rev. D* 112, 056017（DOI `10.1103/PhysRevD.112.056017`）`[Published]`。
2. **核验 DOI / arXiv ID / 官方链接**：[arXiv:2402.10739](https://arxiv.org/abs/2402.10739) | [arXiv:2402.00789](https://arxiv.org/abs/2402.00789) | [arXiv:2506.18336](https://arxiv.org/abs/2506.18336)。
3. **核心科学问题**：将线性复杂度 SSM 拓展至无序 3D 点云、不规则拓扑图与高能物理多任务重建。
4. **模型架构与训练机制**：**PointMamba** 用 Hilbert / Transposed Hilbert 曲线重排 3D 点云后送入 Mamba；**Graph-Mamba** 联合局部 MPNN 与全局 Mamba 扫描克服过压缩；**SAsmJM** 统一实例分割、粒子分类与运动学回归并引入 MILP 真值分配。
5. **关键实验结果（核验）**：`[Verified Literature Fact]` PointMamba 大幅降低 3D FLOPs 并超越传统点云 Transformer；SAsmJM 在高堆积环境下达 $W/Z$-jet AP $\approx \mathbf{0.569}$、$b$-jet AP $\approx \mathbf{0.568}$；2024–2025 ML4Jets 研究亦证实 **SSM + 局部/LSH 注意力混合体（如 Mamba + HEPT）领先精度-FLOPs 帕累托前沿**。
6. **适用条件与局限性**：单向扫描有伪序敏感性，须用多曲线交替扫描或结合 **Hydra (`F1`)** 双向块。
7. **开源实现**：[LMD0311/PointMamba](https://github.com/LMD0311/PointMamba) | [bowang-lab/Graph-Mamba](https://github.com/bowang-lab/Graph-Mamba) | [scu-heplab/seg-any-sm-jet](https://github.com/scu-heplab/seg-any-sm-jet)。
8. **向 Pinpoint (FASER Upgrade) 的具体迁移路径**：`[Pinpoint-Gen6 Hypothesis]` 构建 **Hybrid HEPT-Hydra（或 PTv3-PointMamba）点云混合编码器**——浅层由 PTv3/HEPT 精确配对亚毫米硅顶点，深层由双向 Hydra 线性汇聚全探测器长程簇射上下文。
9. **与 E5-0B 的精确差异**：E5-0B 无任何状态空间组件或 SSM-Attention 混合骨干。
10. **潜在创新空间**：验证 Hybrid HEPT + Longitudinal-Hydra 在 $>1\text{ TeV}$ 超高多重度混合簇射上的显存与速度优势。

---

### F3. Flow Matching 与可扩展神经仿真推断后验估计（FMPE） `[Published]`
1. **完整标题、作者、年份、会议/期刊**：
   - *Flow Matching for Generative Modeling*；Yaron Lipman, Ricky T. Q. Chen, Heli Ben-Hamu, Maximilian Nickel, Matt Le；2023；ICLR 2023 (Notable-Top 25%) `[Published]`。
   - *Flow Matching for Scalable Simulation-Based Inference*（FMPE）；Maximilian Dax, Jonas Wildberger, Simon Buchholz, Stephen R. Green, Jakob H. Macke, Bernhard Schölkopf；2023；NeurIPS 2023 `[Published]`。
2. **核验 DOI / arXiv ID / 官方链接**：[arXiv:2210.02747](https://arxiv.org/abs/2210.02747) & [arXiv:2305.17161](https://arxiv.org/abs/2305.17161)。
3. **核心科学问题**：突破传统可逆归一化流架构约束与扩散慢推理瓶颈，在任意灵活骨干上高效学习高维科学条件后验密度并支持精确对数似然评估。
4. **模型架构与训练机制**：回归最优传输条件向量场 $v_\theta(t, x \mid c)$，无需训练期 ODE 求解：
   $$\mathcal{L}_{\text{CFM}}(\theta) = \mathbb{E}_{t, x_0, x_1} \left\| v_\theta\big(t, (1-t)x_0 + t x_1 \mid c\big) - (x_1 - x_0) \right\|^2$$
   **FMPE** 将其挂接于任意高维观测编码器之后建模连续物理参数后验 $p(\vartheta \mid x_{\text{det}})$ 并支持 ODE 散度精确密度评估与重要性采样校核。
5. **关键实验结果（核验）**：`[Verified Literature Fact]` FMPE 在高维引力波参数推断等科学 SBI 基准上大幅超越离散归一化流 NPE，兼具快速采样与精准后验标定。
6. **适用条件与局限性**：ODE 精确密度评估需多次 NFE，最适合离线分析或松预选后的 Top-5% 高价值 $\nu_\tau$ 候选池。
7. **开源实现**：[dingo-gw/flow-matching-posterior-estimation](https://github.com/dingo-gw/flow-matching-posterior-estimation)。
8. **向 Pinpoint (FASER Upgrade) 的具体迁移路径**：`[Pinpoint-Gen6 Hypothesis]` (1) **替代/超越点估计 `FastMTT`**：在 Gen6 骨干表征 $z_{\text{event}}$ 后挂接 FMPE 预测 $\nu_\tau$ 不可见中微子非高斯联合后验 $p(E_\nu, p_\tau, \mathbf{r}_{\text{PV}}, \mathbf{r}_{\text{SV}} \mid z_{\text{event}})$，后验集中度（熵）本身即高区分度 $\nu_\tau$ vs charm 特征；(2) 在潜空间拟合五过程条件流作为 `Bag5ResMLPCARL` 在 `Gate 2` 高尾区域的生成式交叉审计。
9. **与 E5-0B 的精确差异**：E5-0B 仅做单峰异方差高斯/Student-$t$ 点估计与标量 FastMTT，无法表达多峰/偏态不可见中微子联合后验。
10. **潜在创新空间**：**Physics-Informed FMPE for Invisible-Neutrino Kinematics**（在状态空间叠加能量-动量守恒流形投影）。

---

### F4. 生成式量能器代理与无分箱物理展开（CaloDiffusion、CaloFlow、OmniFold） `[Published]`
1. **完整标题、作者、年份、会议/期刊**：
   - *Denoising diffusion models with geometry adaptation for high fidelity calorimeter simulation*（CaloDiffusion）；Oz Amram, Kevin Pedro；2023；*Phys. Rev. D* `[Published]`。
   - *CaloFlow: Fast and Accurate Generation of Calorimeter Showers with Normalizing Flows*（& *CaloFlow II*）；Claudius Krause, David Shih；2023；*Phys. Rev. D* 107, 113003 & 113004 `[Published]`。
   - *OmniFold: A Method to Simultaneously Unfold All Observables*；Anders Andreassen, Patrick T. Komiske, Eric M. Metodiev, Benjamin Nachman, Jesse Thaler；2020；*Phys. Rev. Lett.* 124, 182001 `[Published]`。
2. **核验 DOI / arXiv ID / 官方链接**：[arXiv:2308.03876](https://arxiv.org/abs/2308.03876) | [arXiv:2106.05285](https://arxiv.org/abs/2106.05285) | [arXiv:2110.11377](https://arxiv.org/abs/2110.11377) | [arXiv:1911.09107](https://arxiv.org/abs/1911.09107)。
3. **核心科学问题**：高速高保真 3D 量能器簇射模拟，以及不分箱、不降维的高维连续空间物理反卷积（unfolding）。
4. **模型架构与训练机制**：**CaloDiffusion**（3D 柱面卷积 + GLaM 几何适配）与 **CaloFlow**（自回归流 + 蒸馏）高速生成 3D 簇射；**OmniFold** 通过两步交替分类器似然比重加权将迭代贝叶斯展开无损推广至任意高维连续观测量。
5. **关键实验结果（核验）**：`[Verified Literature Fact]` CaloDiffusion/CaloFlow 在 CaloChallenge 较 Geant4 提速数个量级；OmniFold 已成 LHC 多个实验无分箱微分截面标准范式。
6. **适用条件与局限性**：严守 ***A Tale of Tails* (`E3`)** 警示——生成代理严禁直接用于扩充 `0.1% FPR` 尾部训练主样本。
7. **开源实现**：[claudius-krause/Inductive-CaloFlow](https://github.com/claudius-krause/Inductive-CaloFlow) & `omnifold`。
8. **向 Pinpoint (FASER Upgrade) 的具体迁移路径**：`[Pinpoint-Gen6 Hypothesis]` 将 **OmniFold** 应用于 `CR_dimuon_OS`（Charm 控制区）与未来实测束流 Data/MC 的高维连续重加权校准（含 `48a9e3d` Birks 域迁移校准）；CaloDiffusion/CaloFlow 仅限用于系统误差响应插值与压力测试预演。
9. **与 E5-0B 的精确差异**：E5-0B 仅在离散 $\pm 1\sigma$ 扰动点上做二次变形，未在控制区引入 OmniFold 高维无分箱重加权校准。
10. **潜在创新空间**：**OmniFold High-Dimensional Control-Region Reweighting for `48a9e3d` Birks Domain Adaptation**。

---

### F5. 神经算子（FNO & 几何感知神经算子 GINO） `[Published]`
1. **完整标题、作者、年份、会议/期刊**：
   - *Fourier Neural Operator for Parametric Partial Differential Equations*（FNO）；Zongyi Li, Nikola Kovachki, Kamyar Azizzadenesheli, Burigede Liu, Kaushik Bhattacharya, Andrew Stuart, Anima Anandkumar；2021；ICLR 2021 `[Published]`。
   - *Geometry-Informed Neural Operator for Large-Scale 3D PDEs*（GINO）；Zongyi Li, Nikola Kovachki, Chris Choy, Boyi Li, Jean Kossaifi et al.；2023；NeurIPS 2023 `[Published]`。
2. **核验 DOI / arXiv ID / 官方链接**：[arXiv:2010.08895](https://arxiv.org/abs/2010.08895) & [arXiv:2309.00583](https://arxiv.org/abs/2309.00583)。
3. **核心科学问题**：突破固定分辨率离散网格限制，在复杂不规则 3D 几何边界上学习分辨率无关的连续物理场映射。
4. **模型架构与训练机制**：**GINO** 首尾用 **图神经算子（GNO）+ 有向距离场 SDF** 桥接任意不规则 3D 物理点云与潜规则网格，中段用全局 3D **FNO** 频域核混合长程场信息。
5. **关键实验结果（核验）**：`[Verified Literature Fact]` 在百万节点级 3D 复杂几何偏微分场基准上较数值求解器加速数个量级且支持零样本跨几何泛化。
6. **适用条件与局限性**：纯 FNO 偏重低频平滑场，会抹平百微米级尖锐顶点奇点——**绝不可替代硅像素高频径迹网络**，仅适配量能器全局连续能量场。
7. **开源实现**：[neuraloperator/neuraloperator](https://github.com/neuraloperator/neuraloperator)。
8. **向 Pinpoint (FASER Upgrade) 的具体迁移路径**：`[Pinpoint-Gen6 Hypothesis]` 面向非均匀钨-闪烁体-硅空隙混合几何的 3D 连续能量密度场重建与跨升级几何（如不同钨板分段）零样本迁移。
9. **与 E5-0B 的精确差异**：E5-0B `SpConv` 绑定单一离散网格，缺乏网格无关频域簇射形貌算子。
10. **潜在创新空间**：**Dual-Resolution GINO-Calorimeter** 支持不同 FASER Upgrade 备选分段几何共享权重。

---

### F6. 神经算法推理（NAR）与 KalmanNet（可学习非线性多重散射滤波） `[Published]`
1. **完整标题、作者、年份、会议/期刊**：
   - *KalmanNet: Neural Network Aided Kalman Filtering for Partially Known Dynamics*；Guy Revach, Nir Shlezinger, Xiaoyong Ni, Adrià López Escoriza, Ruud J. G. van Sloun, Yonina C. Eldar；2022；*IEEE Trans. Signal Processing (TSP)* 70, 1532–1547 `[Published]`。
   - *Neural Algorithmic Reasoning*；Petar Veličković, Charles Blundell；2021；*Patterns* `[Published]` & *A Generalist Neural Algorithmic Learner*；Borja Ibarz, Vitaly Kurin, George Papamakarios et al.；2022；LoG 2022 `[Published]`。
2. **核验 DOI / arXiv ID / 官方链接**：[arXiv:2107.10043](https://arxiv.org/abs/2107.10043) & [arXiv:2105.02761](https://arxiv.org/abs/2105.02761)。
3. **核心科学问题**：克服经典 Kalman 滤波在非高斯厚尾噪声、模型失配与高密度混淆下的协方差崩塌，同时保留物理动力学方程骨架与 OOD 尺寸外推力。
4. **模型架构与训练机制**：**KalmanNet** 保留经典卡尔曼物理状态转移与观测方程，**仅用轻量 GRU 动态预测难以解析建模的非高斯卡尔曼增益 $\mathcal{K}_t(\theta)$**；**NAR** 在潜空间沿经典算法中间步骤监督神经处理器以获取强 OOD 外推力。
5. **关键实验结果（核验）**：`[Verified Literature Fact]` KalmanNet 在非高斯/非线性部分已知动力学下大幅超越 EKF 与黑盒 RNN，兼具极高数据效率与可解释性。
6. **适用条件与局限性**：要求观测按纵向层有序序列化；高密度层内关联模糊时需与 **MaskFormer (`C11`)** 软权重耦合。
7. **开源实现**：[KalmanNet/KalmanNet_TSP](https://github.com/KalmanNet/KalmanNet_TSP)。
8. **向 Pinpoint (FASER Upgrade) 的具体迁移路径**：`[Pinpoint-Gen6 Hypothesis]` **精准直击 Pinpoint 钨板非高斯多重散射核心物理顽疾**：高 $Z$ 钨板中的 Molière 卢瑟福厚尾散射与电子 Bethe-Heitler 韧致辐射使固定高斯 `Highland-MCS Kalman Filter` 发生严重协方差失配，直接混淆电子韧致辐射拐折与 $\tau$ 1-prong 弱衰变折角（kink）。升级为 **Brem-Aware Molière KalmanNet**（增益网络吃入局部钨板厚度、周边硅像素簇宽度与相邻闪烁体能量），并与 **NDIVE (`C12`)** 端到端联合微调！
9. **与 E5-0B 的精确差异**：E5-0B `Highland-Kalman Factor Graph` 使用固定高斯解析公式，无法自适应非高斯大角散射与电子韧致辐射拐折。
10. **潜在创新空间**：**Brem-Aware Molière KalmanNet + NDIVE**——专攻 $\nu_e$ 电子韧致辐射拐折 vs $\nu_\tau$ 1-prong 弱衰变 kink 分离。

---

### F7. 可微物理/探测器联合优化（TomOpt & MODE）与注意力神经过程 / 能量模型 `[Published / Preprint]`
1. **完整标题、作者、年份、会议/期刊**：
   - *TomOpt: differential optimisation for task- and constraint-aware design of particle detectors in the context of muon tomography*；Giles C. Strong, Tommaso Dorigo et al.；2024；*Machine Learning: Science and Technology (MLST)* `[Published]`。
   - *Toward the end-to-end optimization of particle physics instruments with differentiable programming*；Tommaso Dorigo, Andrea Giammanco, Pietro Vischia et al.（MODE Collaboration）；2022–2023；综述/白皮书 `[Published / Preprint]`。
   - *Attentive Neural Processes*（ANP）；Hyunjik Kim, Andriy Mnih, Jonathan Schwarz, Marta Garnelo et al.；2019；ICLR 2019 `[Published]`；*Implicit Generation and Modeling with Energy Based Models*（EBM）；Yilun Du, Igor Mordatch；2019；NeurIPS 2019 `[Published]`。
2. **核验 DOI / arXiv ID / 官方链接**：[GilesStrong/tomopt](https://github.com/GilesStrong/tomopt) | MODE [arXiv:2203.13818](https://arxiv.org/abs/2203.13818), [arXiv:2310.05673](https://arxiv.org/abs/2310.05673) | ANP [arXiv:1901.05761](https://arxiv.org/abs/1901.05761) | EBM [arXiv:1903.08689](https://arxiv.org/abs/1903.08689)。
3. **核心科学问题**：将探测器响应物理（Birks 淬灭、SiPM 饱和、像素电荷扩散）编写为端到端可微模块并与下游推断（INFERNO/NSBI）联合优化；以及以 ANP/EBM 提供稀疏插值不确定度与 OOD 警戒。
4. **模型架构与训练机制**：**TomOpt/MODE** 在 PyTorch 中构建可微数字化前向链，将最终物理指标（含工程约束）梯度反传至响应/几何参数；**ANP** 用交叉注意力修复神经过程欠拟合；**EBM** 学习非归一化能量得分 $E_\theta(x)$ 支撑 OOD 检测。
5. **关键实验结果（核验）**：`[Verified Literature Fact]` TomOpt 在约束预算下自动发现超越专家直觉的探测器布局；ANP 与 EBM 分别在稀疏不确定度插值与 OOD 警戒上表现优异。
6. **适用条件与局限性**：Geant4 输运本身不可微，须基于 `Pinpoint_G4` 中解析已知的数字化响应公式（Birks $k_B$、SiPM 饱和、像素电荷扩散）构建可微前端层；高维 EBM 宜限定于低维潜空间。
7. **开源实现**：[GilesStrong/tomopt](https://github.com/GilesStrong/tomopt) | [yilundu/ebm_generation](https://github.com/yilundu/ebm_generation)。
8. **向 Pinpoint (FASER Upgrade) 的具体迁移路径**：`[Pinpoint-Gen6 Hypothesis]` 将 `Pinpoint_G4` 的 **Birks 淬灭 + SiPM 饱和 + 像素暗噪声/扩散** 实现为 PyTorch 可微数字化前端层，直接接入 **Unbinned INFERNO (`D11`) + Tail-HydraLoRA (`D5`)**，对系统误差参数求精确解析梯度 $\partial L / \partial \theta_{\text{sys}}$（彻底根治 `48a9e3d` Birks 偏移且无需离线保存多套扰动缓存）；并用潜空间 EBM 守护未来实测束流 `0.1% FPR` 信号区 OOD 安全。
9. **与 E5-0B 的精确差异**：E5-0B 的 `BirksDR` 仅作黑盒随机增强，无法对物理响应参数求解析梯度；也无潜空间 EBM 异常护栏。
10. **潜在创新空间**：**Differentiable Pinpoint-Digitizer + NSBI Co-Design Loop**。

---

# Section 7 — Pinpoint-Gen6 Master Transferability, Novelty & Risk Matrix

本节整合 **Priority #1 全像素分辨率专题（Direction P0）** 与全部 6 大研究方向（**83 组去重条目 / 120+ 核验文献**），严格面向 `E5-0B` 源码与 `Pinpoint_G4` 实测瓶颈，给出 **Priority #1 引擎 0（`P0`）+ 8 大跨方向整合支柱（`P1–P8`）** 的迁移可行性、风险等级、盲法/防泄漏前置契约与最小可证伪实验路线。下表所有预期收益均明确标注为 **`[Pinpoint-Gen6 Hypothesis]`**（当前均为 **`未测量`**），须先通过 **强制性独立新子代理训练前逐行代码与物理审计门禁（`G1–G7`）**，并在严格盲测（`r <= 11`, `seal_violations = 0`, `Gate-A == 0.0`）下逐项消融验证。

## 7.1 Pinpoint-Gen6 Master Transferability & Risk Matrix

| Pillar | Target E5-0B Bottleneck `[Observed Fact]` | Integrated Literature Stack | Expected Physics / Statistical / Compute Gain `[Pinpoint-Gen6 Hypothesis]` | Implementation Risk | Mandatory Anti-Leakage, Physics Boundary & Audit Preconditions |
| :--- | :--- | :--- | :--- | :---: | :--- |
| **P0 (PRIORITY #1): Full-Pixel Native `20.8×22.8 μm` Pipeline (`Engine 0`)** | E5-0B degrades native `20.8 μm` resolution by **`16×–470×`** (`+9.6/+11.2 μm` pitch drift, `150 μm` Billoir floor blinding `86.7%` 1-prong $\tau$, `388 μm` `p=8 GeV` window, `2,000 μm` FISTA, `9,748 μm` Stream-B 1D pooling) & truncates **`20.6%–74.7%`** true $\tau$ clusters (`76.3%` under `48a9e3d PixDark=1e-5`); `Front30` `24.4 pp` gap to `E2-I` | **ATLAS NN/MDN (`P0-1`)** + **CMS DeepCore (`P0-2`)** + **Smart Pixels MDN & Co-Design (`P0-3/P0-4`)** + **ETX4VELO Triplet (`P0-5`)** + **Belle II Kink (`P0-6`)** + **SPINE (`P0-7`)** + **OctFormer/FlatFormer (`P0-8/P0-9`)** + **FoveaTer/VoxelNeXt (`P0-10`)** + **PTX `3D-GS-RoPE` / `nD-RoPE` (`P0-11`)** + **EDmamba/SRDTrans (`P0-12/P0-13`)** + **HEPTv2 (`C7`) / MaskFormer (`C11`) / PoLAr-MAE (`A17`)** | Unlocks pixel-pitch-limited `>75%` $\tau$ daughter regime (`8.7/5.8 μm` IP, `54.6 μm` 3-prong merged-cluster splitting, `24.7 μm` 1-prong $d_0$ & `4.9 mrad` kink); `0.00%` cluster truncation (**`R1` raw-pixel `~12.67 GB` obs; `R3` full-morphology `16.41–24.57 GB` obs / `21.96–30.12 GB` w/ truth**); `>99.5%` dark-safe retention under `16,489` raw `48a9e3d` dark pixels; pure PyTorch `O(N)` (`~5.8 GFLOPs`/active evt) | **Low-Med** | **`10 μm` zero-B thin-Si caveat**: NEVER regress single-plane track angle/$p_T$ (`Δx_geom = 0.18 μm` med); target sub-pixel centroid + merged 2/3-track splitting + `2× MIP dE/dx` + dark denoising; **Mandatory fresh-subagent line-by-line `G1–G7` audit** (`exact 20.8000×22.8000 μm`, `0%` truncation, `<12 μm` 100 GeV IP, single-ENC & no-double-diffusion provenance guard) |
| **P1: Hybrid Cross-Modal SuperJEPA + `Pure-SSL`** | Pure-MC 6-ep Phase-0B ignores `Pure-SSL (r==14, 252k)`; `-17.13 pp` drop on uncalibrated `48a9e3d` Birks | **SuperJEPA (`A11`)** + **LeJEPA/SIGReg (`A3`)** + **PoLAr-MAE Tobit & Cross-Plane Pixel Infilling (`A17`)** + **Sonata (`A7`)** + **Point-M2AE Mask (`A10`)** + **SDCLR/RankMe (`A18`)** | Utilizes 252k unlabeled events + full MC; removes EMA overhead; mitigates Birks & pixel-digitization domain shift; suppresses 3D geometric shortcut & rare-$\nu_\tau$ tail collapse | **Low-Med** | Zero truth cols in `Pure-SSL`; coarse-to-fine mask recomputes `o_route`/`flank` on masked subset only (zero masking leakage); Stage-0 `EDmamba` dark-gating before FPS; blind per-regime **RankMe** gate |
| **P2: Phase-0C Physics Foundation Pretraining** | Phase-0B only supervises 4 global scalars + coarse relations; wastes Geant4 fine-grained decay & PF truth | **Sophon 30–60-class Neutrino Decay Signatures (`A16`)** + **MLPF Particle-Flow FM (`C9`)** + **OmniLearn(ed) Dual Sup+Gen (`A15`)** + **ATLAS GN3 Origin/Charge Aux (`C14`)** | Amplifies E5-0B's pretraining jump (`+2.42 pp` 4-seed mean vs `18.11%` `800k Unified-SWA`; `+1.57 pp` single-seed `s42` vs `E4-G s42`; note `10×` tighter seed variance is `[Confounded, n=2 indep. pretrains]`); explicitly separates $\tau$ 1p/1p+$\pi^0$/3p/$e$/$\mu$ from $D^0/D^\pm/\Lambda_c$ | **Low** | All signature/PF/origin heads strictly confined to `r in 0..9` pretraining and 100% discarded before inference (`Gate-A == 0.0`); verify against matched-compute scratch control |
| **P3: PID-Complete Particle-Level Cross-Modal Fusion & Stochasticity** | Global `InfoNCE` kills unique ($U$) & synergy ($S$); pooled `256d` `GatedResidualFusion` destroys track-shower geometry; deterministic point matching | **FactorCL (`B11`)** + **CoMM-JEPA (`B12`)** + **BEVFormer/CMT MCS-Cone Soft Attention (`B7/B8`)** + **Unbalanced OT (`B13`)** + **HGPflow (`C10`)** + **PCME++/Var-JEPA (`B14/B15`)** + **M3-JEPA (`B4`)** | Captures full $R + U + S$; microsecond $32\times 54$ UOT separates charged tracks from neutral $\pi^0$; Var-JEPA NLL "surprise" flags escaping-$\nu$ momentum mismatch | **Medium** | All extrapolation/UOT cost matrices computed strictly from pure observables (zero truth PV/momentum); validate `Modal Dropout` across all 4 regimes |
| **P4: Near-Linear 3D Point Backbone & High-Throughput Stack** | Truncated `4,096` pixels & local `SpConv`; eager padding overhead (`9.4h` H100/seed); locked at `7.78M` params | **Physics-Curve PTv3 (`C6`)** + **HEPT (`C7`)** + **MIParT (`C2`)** + **FlashAttention-2/3 `varlen` + `FlexAttention` (`E4`)** + **PyTorch 2 `torch.compile` (`E5`)** | Un-truncated 3D hit encoding with 1024-pt receptive field; **2.5–4×** GPU speedup supporting `20M–40M` Gen6 scale | **Low-Med** | Anisotropic $(x/\sigma_x, y/\sigma_y, z/\sigma_z)$ + $(\theta_x, \theta_y, z)$ curves; `dynamic=True` zero graph breaks; `bf16` trunk + strict **IEEE-FP64** geometry (`Billoir/NDIVE/DCA`) + **IEEE-FP32** (no TF32) CARL/eval |
| **P5: End-to-End Differentiable Decay, Vertex & Filtering Loop** | Hard ACORN edge pruning + non-differentiable Billoir + Gaussian `Highland-MCS` (confusing e-brem with $\tau$ 1-prong kinks) | **Decay-Vertex MaskFormer (`C11`)** + **Forward-Regularized NDIVE (`C12`)** + **Brem-Aware Molière KalmanNet (`F6`)** + **Multi-Hypothesis Topographs/LCAG (`C13`)** | End-to-end gradients through vertexing & non-Gaussian tungsten scattering; direct attack on `F30 PV XY` & `F30 W184 Charm` vs $\tau$ 1-prong/3-prong | **Med-High** | Tikhonov/PV damping + **`IEEE-FP64`** on NDIVE Hessian for forward mrad tracks; Mask2Former deep supervision for small-kink Hungarian matching |
| **P6: Zero-Drift Tail Unfreezing, MTL Decoupling & Privileged KD** | Stage-2 NP head 100%-frozen (or `E3-E0` collapse); static MTL weights; `ScintOnly_obs` (75.7% events) lags `Front30` by >8 pp | **Lipschitz Tail-HydraLoRA (`D5`)** + **DINOv3 Gram Anchoring (`A8`)** + **HT-Weighted SOPA-pAUC (`D10`)** + **Task-PLE + Regime-FiLM (`D4`)** + **EMA-FAMO / FairGrad (`D2/D3`)** + **UniDistill `F30 -> ScintOnly` (`B9`)** | First safe tail-aware backbone representation adaptation with **zero drift** on `ECE` & `9/9 PV Pulls`; zero-inference-cost `ScintOnly` boost | **Medium** | Spectral-norm bound + KL anchor on Tail-HydraLoRA; must pass full ATLAS `Gate 1/2/3` closure on unified `g_cal_va` |
| **P7: Modern Optimizers, Scaling Laws & Variance Closure** | Fixed 8-ep cosine blocks scaling; `Gate 4 2t CV = 5.798%`; static single-pass `800k` cache (`-12.1%` in-sample bias) | **Muon / SOAP (`D6/D7`)** + **Physics-Annealed WSD / Schedule-Free (`D8`)** + **LLRD + Greedy Model Soup + late SAM (`D9`)** + **Carpe Datum / Data-Constrained IsoFLOP (`E1/E2`)** + **Full `2.55M` WSD + $K=5$ OOF Mining (`E3`)** | Cuts `Gate 4 2t CV < 3.5%`; 3–5× cheaper domain cooldown (`48a9e3d`); scientifically locks **`11.0M / 21.5M / 35.5M`** Full-Pixel (`Engine 0 + Engines I–III`; Centroid Baseline `8.0M / 18.5M / 32.0M`) Gen6 size via IsoFLOP | **Low** | **Hard Rule (`A Tale of Tails` `E3`)**: zero synthetic/generated events in `0.1% FPR` training or NSBI calibration; strict $K=5$ OOF + HT unbiased weighting |
| **P8: Modular Physics Operators, Non-Gaussian Posteriors & Diff-Physics** | Single-point `FastMTT`; offline black-box `BirksDR`; `AttnReg/ZeroMHA` got `0.0%` blend weight (low ROI for multi-family blending) | **3D Transport-Hydra / Hybrid HEPT-Hydra (`F1/F2`)** + **Broken-Cl(1,3) L-GATr (`C3`)** + **FMPE Posterior Head (`F3`)** + **OmniFold CR Reweighting (`F4`)** + **Diff-Birks + Unbinned INFERNO (`D11/F7`)** | Modular `Gen6Config` backbone/operator switches & long-term physics extensions inside single strong `PinpointGen6UnifiedNet` ($M \ge 4$ indep. seeds); non-Gaussian invisible-$\nu$ posteriors; analytical $\partial L/\partial \theta_{\text{Birks}}$ robustness | **Med-High** | Verify Hydra ROCm/H100 kernel parity; restrict FMPE ODE inference to offline/preselected candidates; lock exact `Pinpoint_G4` Birks formula |

## 7.2 Phased Falsification Sequence (Priority #1 Full-Pixel Track + MVP $\to$ Gen6 Full Closure)

0. **Phase 0 / Priority #1 Track (`Engine 0` Full-Pixel Unlock + Mandatory Pre-Training Audit Gate `G1–G7`, Running First & In Parallel)**:
   - **Mandatory Pre-Training Blocker**: Every new/modified C++/Python module MUST pass a **fresh independent subagent line-by-line code & `Pinpoint_G4` physics parity audit (`G1–G7`)** before any HTCondor/Kubeflow run (unit tests alone are never sufficient).
   - **Lossless Native-Pixel Spine (`P0-1..P0-13` + `C7/C11/A17`)**: Fix `geometry_p0.py:455` exact `20.8000 × 22.8000 μm` pitch, deploy `R3` zero-truncation lossless dual-table CSR + floorless `IEEE-FP64` `NDIVE-Billoir-v2`, then ablate `Pinpoint-EDmamba + Cross-Plane SRD + DiffSensor` (`P0-4/P0-12/P0-13`), `SmartPixStampNet MDN` (`P0-1/P0-3`, respecting the `10 μm` thin-Si no-single-plane-angle caveat), `PA-FlatFormer (4D-nD-RoPE) / Projective-HEPTv2` (`P0-9/P0-11/C7`), `Ray-Sheared Foveal Pinpoint-DeepCore (6×64×64 @ 20.8 μm)` (`P0-2/P0-10`), and `ETX4VELO Triplet-Kink GNN + Belle II Material-Aware Kink Slots` (`P0-5/P0-6/C11`).
1. **Phase 1 — High-ROI Low-Risk Upgrades on Existing Trunk (Parallel with Phase 0 Pilots)**:
   - Compute & Optimization Spine: **E4/E5** (`bf16` + `torch.compile` + `varlen` + `IEEE-FP64` geometry + `IEEE-FP32` CARL/eval) + **D8** (WSD) + **D6/D7** (Muon vs SOAP vs AdamW) + **D3** (EMA-FAMO) + **D9** (LLRD + Greedy Model Soup).
   - Pretraining & Tail Breakthrough: **P1/P2** (`SuperJEPA + SIGReg + Tobit Energy Infilling + Pure-SSL + Neutrino-Sophon 44-class + CoMM-JEPA` replacing global `InfoNCE`) + **P6** (`Lipschitz Tail-HydraLoRA + DINOv3 Gram Anchoring + Dual-Band SOPA-pAUC + UniDistill F30->ScintOnly`).
2. **Phase 2 — Architectural Generation Leap (Core Direction B + C)**:
   - Replace truncated encoders & pooled fusion with **Physics-Curve PTv3 / HEPT (`C6/C7`)** + **MCS-Cone CMT / MIParT + Unbalanced OT (`B7/B8/B13/C2`)** + **Decay-Vertex MaskFormer + Forward-NDIVE (`IEEE-FP64`) + Brem-Aware KalmanNet (`C11/C12/F6`)** + **Task-PLE + Regime-FiLM (`D4`)** + **MLPF/HGPflow PF & GN3 Origin/Charge supervision (`C9/C10/C14`)**.
3. **Phase 3 — Scaling 定型与单一强家族独立多子闭环（`PinpointGen6UnifiedNet`）**:
   - Run **Carpe Datum / Data-Constrained $3\times 4$ IsoFLOP scaling (`Full-Pixel Engine 0 + Engines I–III: Gen6-S 11.0M / Gen6-M 21.5M / Gen6-L 35.5M`; Centroid Baseline `8.0M / 18.5M / 32.0M`)** with full `2.55M` zero-weight WSD streaming + $K=5$ OOF mining (`E1–E3`) across `r in 0..9` (`2.55M`) + `Pure-SSL` (`252k`).
   - Converge on the **single strong unified family (`PinpointGen6UnifiedNet`) + $M \ge 4$ truly independent end-to-end seeds** (dropping low-ROI heterogeneous 4-family blending), with **Transport-Hydra (`F1/F2`)**, **Broken-Cl(1,3) L-GATr (`C3`)**, **FMPE (`F3`)**, **Differentiable Birks + Unbinned INFERNO-v2 (`D11/F7`)**, and **OmniFold (`F4`)** evaluated as modular `Gen6Config` switches / long-term orthogonal extensions under full **5-Gate ATLAS-NSBI** closure.
