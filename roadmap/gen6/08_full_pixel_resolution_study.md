# Pinpoint-Gen6 第一优先级专项研究：原生 `20.8 × 22.8 μm` 全像素分辨率物理利用与 `Engine 0` 统一架构蓝图

- **文档定位**：Pinpoint-Gen6 研究蓝图 Deliverable 8（Priority-#1 全像素分辨率专项研究、`Engine 0: Pinpoint-FullPix-Frontend` 统一架构规范与强制性训练前独立子代理逐行审计宪章）。
- **关联文档**：
  - 架构集成与工程落地：[04_proposed_gen6_architecture.md](04_proposed_gen6_architecture.md)、[07_implementation_ready_technical_design.md](07_implementation_ready_technical_design.md)。
  - 上游审计、文献与实验路线：[01_current_architecture_and_bottleneck_audit.md](01_current_architecture_and_bottleneck_audit.md)、[02_comprehensive_literature_review.md](02_comprehensive_literature_review.md)、[03_candidate_research_proposals.md](03_candidate_research_proposals.md)、[05_controlled_experimental_roadmap.md](05_controlled_experimental_roadmap.md)、[06_prioritisation_and_publication_strategy.md](06_prioritisation_and_publication_strategy.md)。
- **证据与盲态边界**：
  - 本报告全部硬件几何、响应逻辑、截断率、散射积分与存储测算均逐行核验自 `/eos/home-x/xcheng/FASER/Pinpoint/Pinpoint_G4`（`dbbdb51` 与 `48a9e3d` 源码）、`src/analysis/flavour/gen5/` 全链路源码，以及已批准开放集 **`Dev-Train (r_mod20 in 0..9)`**（`dev_train_index.parquet` 全量 `2,548,118` 事例与 `10085–10088` `r=0..5` 原始 ROOT 文件 `12,000` 事例，含 `615` 例 `Front30_true` 与 `255` 例 `Front30_true` $\nu_\tau$）。严格零触碰已退役 `r == 15` 及永久封存评估集（`r >= 16`、`Cal-A`、`Cut-B`、`Confirm`）。
  - 全文严格区分 **`[实测事实 / Fact]`** 与 **`[研究假设 / Hypothesis]`**。

---

## 执行摘要（核心物理翻转与 `Engine 0` 顶层架构）

1. **物理极限颠覆“厚钨板散射淹没像素精度”的传统直觉 `[Fact]`**：在 FASER Upgrade 的高能能谱下（`Front30_true` $\nu_\tau$ 中位 $E_\nu = 644.9\text{ GeV}$、$E_\tau = 315.5\text{ GeV}$、带电 $\tau$ 子体中位 **$E_{\text{daughter}} = 61.3\text{ GeV}$**，`P25 = 28.0 GeV`, `P75 = 181.0 GeV`, `P90 = 316.0 GeV`），穿过 1 层 `Front30` 模组（`30.010 mm`, `2.9668 X_0`）的精确 Highland 多次库仑散射（MCS）横向位移仅 **`7.3 μm`**（`100 GeV` 时仅 **`4.5 μm`**）——当 $E > 21.5\text{ GeV}$ 时已小于单像素节距 `20.8 μm`，当 $E > 74.7\text{ GeV}$ 时甚至小于单像素 RMS `6.00 μm`。超过 **`75%`** 的 $\tau$ 衰变子体处于**像素节距主导（pixel-pitch limited）**区间：在精确 `W_Front` 中心杠杆臂 `L_ext = 12.505 mm` 下，理论 2 平面反推撞击参数分辨率 $\sigma_{d_0}$ 在 `61.3–500 GeV` 达 **`8.9–9.4 μm`（`dbbdb51`）** 与 **`5.7–6.5 μm`（`48a9e3d` `3.0 μm` 扩散）**（`100 GeV` 精确为 **`9.1 / 6.0 μm`**；若顶点距 `W_Front` 出射面 `1.25 mm` 即 `L_ext = 11.25 mm`，则为 `8.7 / 5.8 μm`），令中位 `24.7 μm` 的 1-prong $\tau$ 撞击参数（`86.7% < 150 μm`）具备 **`3–10σ`** 硬件显著度，中位 `4.9 mrad` 的 1-prong Kink 具备 **`8.6–10σ`** 硬件显著度。
2. **现役 `E5-0B` 将原生 `20.8 × 22.8 μm` 硬件分辨力系统性摧毁了 `16×` 至 `470×` `[Fact]`**：官方 ROOT 文件 `Hits/pixelHits` 本已 **100% 无损保存**全部过阈原始像素，但下游链路层层自残——`geometry_p0.py:455` 节距漂移 `+9.60/+11.20 μm`；`fast_rdf_extractor.hpp` 扔掉全部 2D 簇形态与原始像素；`Phase2/3CSRLoader`（`rn_la_and_stage2.py:1144`）静默切片 `max_pix = 2048` 丢弃 **`20.57%`** 真 $\tau$ 簇（`48a9e3d PixDark=1e-5` 下前 6 层暴跌丢失 **`76.29%`** 并砍光 `Interm150 + IPT`）；`ACORN (384)` 与 `extract_tracklets_gpu (64/平面 + 写死 p=8 GeV -> 388 μm 窗)` 丢弃 **`74.2%–74.7%`** 真 $\tau$ 簇；`FISTA` 用 `2,000 μm` 粗栅格误杀密集 3-prong $\tau$；`DifferentiablePVSVFitter` 硬加 **`150 μm` 方差地板** 致盲 `86.7%` 1-prong $\tau$；`Stream B` 丢弃 `67.31%` $\tau$ 簇后按 1D 线性键 `4:1` 混池，将中位横跨 **`9.748 mm`（`469` 像素！）** 的 4 个簇揉成 1 个 token。
3. **严守 `10 μm` 无磁场薄硅物理诚实边界 `[Fact]`**：PINPOINT 硅敏感层厚仅 **`10.0 μm`** 且靶区 **`B = 0.0 T`**，前向 $\tau$ 子体（中位极角 $\theta = 18.1\text{ mrad}$，P90 `73.5 mrad`）在单层硅内的横向几何扫掠仅 **`0.18 μm`（P90 `0.74 μm = 0.035` 像素）**。**单平面簇长宽比在物理上严格不含前向径迹入射角或 $p_T$ 信息**（与 CMS `100 μm` 厚硅 + `3.8 T` Smart Pixels 截然不同）。Gen6 严禁构造单平面角度回归头，100% 聚焦四项真实高信噪比像素物理：(a) `48a9e3d` `3.0 μm` 扩散亚像素质心（`6.00 → 3.86/3.60 μm`）；(b) `15–55 μm` 准直 2/3-prong 合并簇 2D 拆簇与双峰识别；(c) `<20 μm` 同像素叠加 `2× MIP dE/dx` 鉴别；(d) `16,489` 暗像素无损剥离及跨 15 层微顶点/1-prong Kink 立体几何。
4. **统一收敛为 Priority-#1 `Engine 0 (Pinpoint-FullPix-Frontend)` 与 `R3` 无损存储**：将四项专项提案（`P0-PixA`, `P0-PixB`, `P0-PixC`, `P0-PixD`）收敛为无缝咬合的单一原生全像素硅微顶点引擎（`~7.25M` 参数）；基于无损 `R3` 双表 CSR（全量 `2.55M` `R3` 纯 obs 仅占 **`16.41–24.57 GB`** [含真值 **`21.96–30.12 GB`**]，活性 `F30+Interm` `R3` 纯 obs 仅 **`2.30–3.44 GB`** [含真值 `3.07–4.22 GB`]；对照 `R1` 纯原像素仅 `8.32–12.67 GB` obs）+ GPU 在线 `4×6×64×64` 中央凹光栅化，硅主干峰值显存仅 **`~1.55–2.0 GB`**（整模 `< 8.5 GB`，完美适配 `MIG 1g.12gb` 与 `T4 16GB`），仅耗 **`~5.8 GFLOPs/活性事例`**（全批均摊 `0.6–1.4 GFLOPs`）。
5. **硬性前置治理红线（`Gate-0 / G1–G7`）**：确立**强制性训练前全新独立子代理（Fresh Subagent）逐行代码与物理审计宪章**——在**任何训练作业启动前**，每一个新增或修改的源文件必须由**零共享上下文的全新独立子代理从第 1 行逐行通读至文件末尾（EOF）**，逐字比对官方 `Pinpoint_G4` 源码、官方样本管线与同仓兄弟模块并签署 `G1–G7` 清单；**单元测试是必要条件，但绝非充分条件**。

![Pinpoint-Gen6 Full-Pixel Resolution Physics and Engine 0 Pipeline](figures/fig5_full_pixel_resolution_pipeline.png)

```mermaid
flowchart TD
    ROOT["Official Pinpoint_G4 ROOT: Hits/pixelHits\n100% Lossless Raw Pixels (20.8000 x 22.8000 um, 10 um Si, B=0 T, 15 Planes)"]

    subgraph G0["Mandatory Pre-Training Governance Gate-0 (G1-G7)"]
        AUDIT["Independent Fresh Subagent Line-1-to-EOF Source & Pinpoint_G4 Parity Audit\nZero Author Context | Unit Tests Necessary but NEVER Sufficient | Hard Launch Blocker"]
    end

    subgraph E0_PRE["Engine 0A: Denoising & Provenance-Guarded CMOS Physics (P0-PixC + P0-PixD)"]
        EDM["Stage-0 Pinpoint-EDmamba (86.4K Params, <2.5 ms/evt)\nIntra-Plane Spatial-SSM + X0-Gated Bi-Depth-SSM\nZero-Truth Cross-Plane SRD (Kills 16,489 Raw PixDark / 8,245 Legacy 2x-ENC, Retains >99.7% MIP)"]
        DIFF["DiffCMOSSensorAugmentor (0 Deploy Params, sim_diffusion_um & Single-ENC Guards)\nExact PixelSD.cc 3x3 erf Diffusion + Same-PixelUID 2xMIP Superposition + ENC"]
        R3["Lossless R3 Dual-Table CSR (0.00% Truncation, Exact 0.020800/0.022800 mm Pitch)\n14 B/cl Master + Ragged n_pix>=2 Sidecar (16.4-24.6 GB obs / 22.0-30.1 GB w/ truth per 2.55M)"]
        EDM --> DIFF --> R3
    end

    subgraph E0_ENC["Engine 0B: Full-Pixel Encoding, MDN Splitting & Foveal Retina (P0-PixA)"]
        STAMP["SmartPixStampNet (0.32M): 7x7 Stamp + FiLM(Macro Axis) -> 3-Comp Perm-MDN\nSub-Pixel 3.6-6.0 um + Heteroscedastic Cov + 2xMIP Tag (ZERO Single-Plane Angle Head!)"]
        FLAT["PA-FlatFormer (2.85M): Pure-PyTorch Uncapped O(N*W), W=64, 4D-nD-RoPE (10 um-250 mm)\n4-Axis Alternating Sort (tx-Ray | ty-Ray Shifted | Intra-Plane 2D Morton | Polar Dilated)"]
        FOV["Ray-Sheared Foveal-DeepCore (1.15M): Online GPU 4 x 6 x 64 x 64 @ 20.8x22.8 um\n1.331 x 1.459 mm Aligned Retina -> 2.5D Dilated ConvNeXt + Sub-Pixel GridSample"]
        STAMP --> FLAT
        FLAT --> FOV
        R3 -->|"Raw Pixels in Top-4 Cones"| FOV
    end

    subgraph E0_VTX["Engine 0C: Floorless Sub-10 um Micro-Vertex, Kink & Cross-Detector Bridges (P0-PixB + P0-PixD)"]
        TRIP["Triplet-Kink Line-Graph GNN + Sigmoid MaskFormer (1.95M, 64 Shared-Hit Track Slots)\n4-State Physics Triplets: Straight | Weak Kink | W-Scatter/Brem | Fake"]
        NDIVE["Floorless FP64 NDIVE-Billoir-v2 (0.50M, 9 Slots: 1 PV + 5 SV + 3 Kink, sigma_reg=2.5-3.2 um)\nEnergy-Adaptive Exact-Stack J_stack MCS + Material X0(z)/lambda_I(z) 1-Prong Kink LLR"]
        BRIDGE["Split-MCS-UOT Bridge + Zero-Scatter IPT (0.091-0.155 mrad; Y 0.100/0.155) <-> Spec Collimator\n+ Full-Pixel Front30/Interm150 -> ScintOnly Privileged LUPI (~0.39M)"]
        TRIP --> NDIVE --> BRIDGE
    end

    SSL["Phase-0C SRD-PixelJEPA/MAE (100% Engine 0 Pretrained on Gen6-Train + Pure-SSL r==14)\nZero-Leak Recompute | sigma_min=2.0 um Laplace | 7x7 Morph Infilling | 6D Kink Surprise"]

    ROOT --> EDM
    R3 --> STAMP
    FOV --> TRIP
    SSL -.->|"Pretrains 100% of Engine 0 + Gram Anchor"| E0_ENC
    SSL -.->|"Pretrains & Injects 6D Kink Surprise"| E0_VTX
    BRIDGE --> DOWN["Feeds PinpointGen6UnifiedNet Engines I-III\n54-Station Cal + Smeared Spec -> MCS-HGPF-UOT -> True-LCAG -> Task-PLE -> Tail-HydraLoRA"]
    G0 -.->|"Mandatory Sign-Off Before ANY Training Job"| E0_PRE
```

---

## 1. 官方 `Pinpoint_G4` 像素探测物理真值与响应机制（`dbbdb51` vs `48a9e3d`）

### 1.1 精确传感器几何、材料堆叠与 `geometry_p0.py:455` 边缘漂移 Bug

逐行核验 `Pinpoint_G4`（`geom.mac`、`DetectorConstruction.hh/.cc`）与官方 MC `10087_000.root:geometry` TTree 的硬件真值（`[Fact]`）：

| 物理量 | `Pinpoint_G4` 源码精确位置 | 精确数值与单位 | 物理含义与核验说明 |
| :--- | :--- | :--- | :--- |
| **X / Y 像素节距** | `geom.mac:14-15`, `DetectorConstruction.hh:261-262` | **`20.8000 μm` (X) × `22.8000 μm` (Y)** | 非正方形 ALICE ITS3 MOSAIX 规格；`pixel_Xpos` / `pixel_Ypos` 实测步长精确为 `0.020800 / 0.022800 mm` |
| **硅敏感层厚度** | `geom.mac:11`, `DetectorConstruction.hh:260` | **`10.0 μm`** `G4_Si` | 超薄外延 CMOS 传感器（$1.07 \times 10^{-4}\,X_0$/层） |
| **靶区磁场** | `DetectorConstruction.cc:509-583, 647-682` | **`B = 0.0 T`** | 全部 15 层硅平面处于零场区（无洛伦兹漂移）；磁场仅始于 `z ≥ -1565.3 mm` 磁谱仪 |
| **有源尺寸与阵列规模** | `geom.mac:18-19`, `DetectorConstruction.cc:435-436` | **`266.0 × 196.0 mm`**；**`12,788 × 8,596` = `109,925,648` pix/面** | 15 平面总像素 **`1,648,884,720`**（16.49 亿）；`+X/+Y` 物理死边条 **`9.60 μm / 11.20 μm`**（`PixelSD.cc:85` 丢弃） |
| **15 层硅平面排布** | `geom.mac:6,22,38`, `DetectorConstruction.cc:428,463-491` | **6 `Front30` (`0..5`) + 6 `Interm150` (`6..11`) + 3 `IPT` (`12..14`)** | 真 Z 步长：`Front30` **`30.010 mm`**（起 `-2991.995`）；`Interm150` **`150.010 mm`**（起 `-2691.935`）；`IPT` **`30.010 mm`** 纯空气（起 `-1734.875`） |
| **`PinpointBlock` (`30.010 mm`) 材料堆叠** | `DetectorConstruction.cc:273,310-324`, `hh:240,254,270,308` | `2mm Al_Back` + `6mm Air` + **`10μm Si`** + `5mm Al_Cool` + **`5mm W_Back`** + `5mm Scint_V` + **`5mm W_Front`** + `2mm Al_Front` | 注释 `hh:299-307` 过时写 `12mm Air / 3.6cm`，实建 `6mm Air / 30.010 mm`；相邻 Front30 硅面总物质预算 **`2.9668 X_0`**（含 `2.8539 X_0` W） |
| **`Interm150` / `IPT` 层间物质预算** | `DetectorConstruction.cc:357-422, 486-491` | `Interm150`: **`20.23 X_0`**（14 块 `5mm W`）；`IPT`: **`2.06 × 10^{-4} X_0`**（纯空气） | `IPT` 近零散射，在 `60.02 mm` 基线上提供 **`0.091–0.155 mrad`** 三平面 OLS 入口矢量（`48a9e3d: 0.091 X / 0.100 Y`；`dbbdb51: 0.141 X / 0.155 Y`；$B_x=0.57\text{ T}$ 磁场沿 Y 偏转） |

> **源码新发现硬件 Bug（`geometry_p0.py:455-456`）`[Fact]`**：`DetectorConstruction.cc:949-959` 按精确节距 `0.020800 / 0.022800 mm` 排布像素并在 `+X/+Y` 端保留 `9.60 / 11.20 μm` 死边条，而 `src/analysis/flavour/gen5/geometry_p0.py:455-456` 错用 `det_w / nx = 0.020800751 mm` 与 `det_h / ny = 0.022801303 mm`，向边缘引入高达 **`+9.60 μm`（0.46 像素）与 `+11.20 μm`（0.49 像素）** 的线性系统漂移。Gen6 强制锁死精确硬件常量 `PITCH_X_MM = 0.020800`、`PITCH_Y_MM = 0.022800`。

### 1.2 电荷共享、同像素叠加、暗噪与无损 ROOT 落盘（`dbbdb51` vs `48a9e3d`）

逐行比对 `git diff dbbdb51..48a9e3d -- Pinpoint/src/PixelSD.cc` 与 `AnalysisManager.cc:221-249`（`[Fact]`）：

| 物理响应环节 | 官方 MC 10085–10088 (`dbbdb51`) | 修复版 HEAD (`48a9e3d`) | 对全像素建模的关键影响 |
| :--- | :--- | :--- | :--- |
| **步长采样与电荷共享扩散** | `preStepPoint`、**`0.0 μm` 无扩散**：`Front30_true` 实测 **`95.564%` 1-pix**（`3.237%` 2-pix、`0.711%` 3-pix，均值 `1.071 pix/cl`） | 步长中点 + **`3×3` 高斯 `erf` 积分扩散（$\sigma_{\text{diff}} = 3.0\,\mu\text{m}$）**：单 MIP **`53.33%`** 扩为 `≥2` 像素（`46.67%` 1-px、`46.17%` 2-px、`4.49%` 3-px、`2.66%` 4-px，均值 `1.631 pix/MIP`） | 扩散将电荷加权质心 X-RMS 从 `6.00 μm` 改善 `36%` 至 **`3.86 μm`**（`≥2`-px 簇达 **`3.60 μm`**；`0.25`-px 量化仅增 `+0.14 μm` → `3.74 μm`）；若只在 `dbbdb51` 上训拆簇网，会误学“`n_pix>=2` 即多径迹”致命捷径！ |
| **同像素多径迹叠加** | `PixelSD.cc:128-136` 对同一 `PixelUID` 仅累加 `edep`（`~2× MIP`），**覆盖丢弃后到粒子的 `trackID/parentID/pdg`** | 完全相同 | `<20 μm` 双径迹/光子转换对在 ROOT 中仅存 1 条击中，单像素 `dE/dx` 与邻层张开是唯一可观测量 |
| **电子学噪声与暗噪 (`PixDark`)** | 无 ENC、无暗噪；硬阈值 `0.000360 MeV`（`100 e- = 0.1169 MIP`） | 物理击中在阈值比较时叠加 `10 e-` ENC（落盘 `edep` 不含噪声）；`PixDark=1e-5` 在 **ENC 循环之后**由 `PixelSD.cc:191-224` 直接向 `hitCollection` 注入全部 **`16,489`** 个**无噪单像素暗点**（精确 `0.000360 MeV = 0.1169 MIP`, `n_pix=1`，100% 落盘进 ROOT）；仅旧版 `fast_rdf_extractor.hpp:1160` 无条件再叠加一次离线 `10 e-` ENC（双 ENC Bug）才将暗点误截半为 `~8,245` 个截断半正态击中 | Gen6 提取器与 `G1` 强制启用 **Provenance 单次 ENC 守卫**（`mc_provenance_id==1` 跳过离线 ENC），Stage-0 `EDmamba` 直面全部 **`16,489`** 原始暗点（与 `1.0 MIP` 分离 `>6σ` 且无跨层共线性），彻底消除暗噪挤爆！ |
| **官方 ROOT 原始分支 (`Hits/pixelHits`)** | **100% 无损保存全部过阈原始像素** `(layerID, rowID, colID, edep)` 与真值谱系 | 完全相同 | **全部 `16×–470×` 空间分辨率损失均人为发生在下游 `PinpointAnalysis` 提取与模型中！** |

---

## 2. `E5-0B` 逐级分辨率摧毁与截断台账（`Pinpoint_G4 ROOT` → `E5-0B` 输出）

下表汇总源码逐行审计与 `Front30_true nutau`（`255` 例中 **`N=230`** 例在活跃硅面产生过阈真 $\tau$ 归属簇，合计 `62,698` 真 $\tau$ 簇；余 `25` 例尚未进入首硅面或无过阈 $\tau$ 簇）及全量 `2.55M Dev-Train` 实测损失（`[Fact]`）：

| 阶段 | 精确源码位置 | 丢弃的物理信息 | 截断上限与实测真 $\tau$ 簇损失率 | 有效横向分辨率（劣化倍数） |
| :--- | :--- | :--- | :--- | :--- |
| **S0. 官方 ROOT `Hits/pixelHits`** | `AnalysisManager.cc:221-241` | 无（仅同像素次径迹 `trackID` 覆盖） | **`0.00%`**（`Front30_true` 均值 `1,622.8` 原像素，P99 `11,787`，max `37,486`） | **`20.8 × 22.8 μm`**（单点 RMS `6.00 μm` / 扩散 **`3.86 μm`**，`1×`） |
| **S1. C++ 8-连通成簇与量化** | `fast_rdf_extractor.hpp:327-465, 1142-1236`；`geometry_p0.py:455` | 永久丢弃全部 2D 原像素、包围盒、2×2 电荷协方差、`e_max/e_sum`、多峰数及 `pix_parent_tid`；边缘节距漂移 `+9.6/+11.2 μm` | **`N_MAX_CLUSTERS = 4096`**：清洁 `dbbdb51` 丢 **`4.66%`**（`11.4%` F30 / `32.2%` $\nu_e$ 超限）；**`PixDark=1e-5` 灾难性丢 `40.30%`（`84.78%` $\nu_\tau$ 事例受损）** | 单簇 `6.00/3.74 μm`；但 `35 μm` 双迹合并率达 **`54.1%` (`dbbdb51`) / `84.4%` (`48a9e3d`)** |
| **S2. CSR 加载器静默腰斩** | `rn_la_and_stage2.py:1144`；`common_phase2.py:1026`；`train_phase5_800k.py:587` | 静默切片 **`[:2048]`**（`mine_train400k_ht.py:140` 更仅 `256`！），因按平面升序排列**直接砍光下游 `Plane 4..14`（`Interm150 + IPT`）** | 清洁丢 **`20.57%`**（`p0..5` 丢 **`24.30%`**，`p6..14` 丢 `18.53%`，`21.74%` 事例受损）；**`PixDark=1e-5` 下 `p0..5` 真 $\tau$ 簇暴丢 `76.29%`！** | `>2048` 下游平面 = **`∞`（完全失明）** |
| **S3. 锚点 KDE & FISTA EM 剥离** | `silicon_tracker.py:304-534` | `800 μm` 锚点 KDE；FISTA 投影到 **`2,000 μm` (`96×88` 像素) 粗网格**，把紧致 3-prong $\tau$/charm 核心误杀为 EM 簇射核心 | 无硬丢点，但以 `r_mip_peeled` 压制核心多叉带电簇 | **`2,000 μm`（`96×` 劣化）** |
| **S4a. ACORN DML 边打分器** | `ec2_spconv_lca.py:462-598` | 截断前 **`384`** 点，且未驱动端到端图构径迹 | 丢弃 **`74.70%`** 真 $\tau$ 簇（`74.78%` $\nu_\tau$ 事例受损） | 丢弃点 `∞` |
| **S4b. `extract_tracklets_gpu`** | `silicon_tracker.py:541-1009` | 每面截 **`64`** 点（Plane 4/5 P90 达 `1,134/1,348`！）；**硬编码 `p=8.0 GeV` (`388 μm` 匹配窗 + `36.6 μm` 假初误差)**；每窗 `min` 单选混淆近距分叉 | 丢弃 **`74.21%`** 真 $\tau$ 簇（`78.70%` F30 事例至少 1 面 `>64` 簇） | **`388 μm` 匹配窗（`19×` 劣化）** |
| **S4c. Kalman-FG + Billoir PV/SV** | `silicon_tracker.py:1016-1394` | `p_eff` 封顶 `120 GeV`；**`L1265` 硬加 `+0.0225 mm² = 150.0 μm` 方差地板**，把 `86.7%` 1-prong $\tau$ 的 IP 显著度压扁至白噪声；仅 Top-`20` 进 `LCAG` | `96 → 20` 径迹后压缩为单一 `128d` 向量 | **`150.0 μm` 硬地板（`17×–26×` 劣化）** |
| **S4d. `Stream B`（名不副实！）** | `unified_spconv_moe_pvsi.py:967-1308` | 根本未读原始像素；`256+256` 截断且弃 `r>45 mm`；**1D 线性键 `pl*4+dx/z+0.5*dy/z` 对角简并后 `4:1` 池化**，把中位 **`9.748 mm`（P90 `24.98 mm`）** 跨度甚至 `4.48%` 跨平面击中强行平均！ | 丢弃 **`67.31%`** 真 $\tau$ 簇（`90.00%` $\nu_\tau$ 事例受损） | **`9,748 μm` 池化模糊（`469×` 劣化！）** |
| **S5. 全局盲池化融合 & MoE** | `ec2_spconv_lca.py:1432-1483`；`unified_spconv_moe_pvsi.py:2128` | 全部像素压成 `z_si (256d)`，与量能器零粒子级空间匹配；`e2_interm` 截断 `[:18]` 盲于后 `36` 站 | 压缩比 `>100×` | **无粒子级空间坐标** |

---

## 3. 全像素分辨率物理信息极限分析（精确计算与边界澄清）

### 3.1 精确分段 Highland MCS 积分、2 平面 IP 误差 $\sigma_{d_0}$ 与 1-Prong Kink 角分辨率

依据 `DetectorConstruction.cc:273,310-324` 精确材料层叠（`1-Front30 = 2.9668 X_0`, `30.010 mm`）与 `W_Front` 中心至下游首硅面 `Si[1]` 的精确杠杆臂 **`L_ext = 12.505 mm`**（`2.5 mm W + 2 mm Al_Front + 2 mm Al_Back + 6 mm Air + 0.005 mm Si`），按精确相关散射传播与 PDG Highland 公式实测计算（注：若顶点位于距 `W_Front` 出射面 `1.25 mm` 处即 `L_ext = 11.25 mm`，`100 / 500 GeV` 的 $\sigma_{d_0}$ 略进一步收窄至 `8.7 / 5.8 μm` 与 `8.6 / 5.5 μm`，物理结论完全不变；`[Fact]`）：

| 粒子能量 $E$ | 1 层 `Front30` MCS 位移 (`30.01 mm, 2.967 X_0`) | 1 层 `Interm150` (`150.01 mm, 20.23 X_0`) | 1 层 `IPT` 空气 (`30.01 mm, 2.06e-4 X_0`) | **2 平面 $\sigma_{d_0}$ (`dbbdb51` 6.0 μm, `12.505 mm`)** | **2 平面 $\sigma_{d_0}$ (`48a9e3d` 3.86 μm, `12.505 mm`)** | **E5-0B 有效 $\sigma_{d_0}$ (`150 μm` 地板)** | **1-Prong Kink 总角误差 $\sigma_{\theta,\text{kink}}$** |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **5 GeV** | `89.6 μm` | `1,180.6 μm` | `0.79 μm` | `38.6 μm` | `38.0 μm` | `154.9 μm` | `4.90 mrad` |
| **20 GeV** | `22.4 μm` | `295.2 μm` | `0.20 μm` | `12.9 μm` | `11.0 μm` | `150.6 μm` | `1.28 mrad` |
| **61.3 GeV** ($\tau$ 子体中位) | **`7.3 μm`** | `96.3 μm` | `0.06 μm` | **`9.4 μm`** | **`6.5 μm`** | `150.3 μm` | **`0.55 mrad`** |
| **100 GeV** | **`4.5 μm`** | `59.0 μm` | `0.04 μm` | **`9.1 μm`** | **`6.0 μm`** | `150.3 μm` | **`0.47 mrad`** |
| **250 GeV** | **`1.8 μm`** | `23.6 μm` | `0.02 μm` | **`8.9 μm`** | **`5.8 μm`** | `150.3 μm` | **`0.41 mrad`** |
| **500 GeV** | **`0.9 μm`** | `11.8 μm` | `0.01 μm` | **`8.9 μm`** | **`5.7 μm`** | `150.3 μm` | **`0.40 mrad`** |

- **关键交叉能量 `[Fact]`**：`1-Front30` 模组 $\Delta x_{\text{MCS}} < 20.8\,\mu\text{m}$ 仅需 **$E > 21.5\text{ GeV}$**，低于单像素 RMS `6.00 μm` 仅需 **$E > 74.7\text{ GeV}$**。由于重味撞击参数 $d_0 \sim \mathcal{O}(c\tau)$ 与能量无关而 MCS $\propto 1/E$，在 FASER Upgrade 能谱下 **`>75%` 的 $\tau$ 带电子体处于像素节距主导区**，且 `48a9e3d` `3.0 μm` 扩散在 `100+ GeV` 将 $\sigma_{d_0}$ 再压缩 **`34%`（`9.1 → 6.0 μm` @ `12.505 mm`；`8.7 → 5.8 μm` @ `11.25 mm`）**！
- **1-Prong $\tau$ 实测分布 (`N=143`, `Front30_true`) `[Fact]`**：真 $d_0$ 中位 **`24.7 μm`**（`P25 = 7.6`, `P75 = 61.0`, `P90 = 225.2 μm`，**`86.7% < 150 μm`**）→ 原生分辨率下为 **`3–10σ`** 强信号，在 E5-0B `150 μm` 地板下被压死为 `0.16σ`；真 1-prong/3-prong 折角中位 **`4.9 mrad`**（`P25 = 2.4`, `P75 = 13.9 mrad`）→ **`8.6–10σ`** 强信号。

### 3.2 近距 3-Prong 张开、合并簇形态学与 `10 μm` 薄硅边界（实测数据）

1. **3-Prong 近距张开与合并率 `[Fact]`**：`Front30_true` 3-prong $\tau$ 在衰变下游第 1 活跃硅面实测最小子体间距（`N=24` 已解析例）中位 **`54.6 μm`**（**`33.3% < 25 μm`、`50.0% < 50 μm`、`58.3% < 100 μm`、`66.7% < 150 μm`**）；第 2 硅面中位 `233.4 μm`（`23.8% < 100 μm`）。两条 MIP 相距 **`25 / 35 / 50 μm`** 时的 8-连通合并率：`dbbdb51` 为 **`92.8% / 54.1% / 3.3%`**，`48a9e3d`（`3.0 μm` 扩散）飙升至 **`100.0% / 84.4% / 20.7%`**。
2. **合并多径迹簇的强形态学指纹（`Front30_true` `dbbdb51` 实测）`[Fact]`**：

| 簇类别 | 样本数 $N$ | 均值 `n_pix` (`≥2` 占比) | 中位 `edep_mip` (`≥1.65` 占比) | 均值包围盒 `(dc × dr)` | 峰值荷比 `e_max/e_sum` | 双峰 (`n_peaks ≥ 2`) 占比 |
| :--- | ---: | :---: | :---: | :---: | :---: | :---: |
| **`tau_1trk`（单径迹 $\tau$ 子体）** | `62,022` | `1.04` (`2.44%`) | `1.03 MIP` (`26.63%`) | `1.02 × 1.02` | **`0.992`** | `0.18%` |
| **`tau_multi_trk`（合并多迹 $\tau$）** | `676` | **`2.57`** (`100%`) | **`1.98 MIP`** (`66.42%`) | **`2.03 × 1.95`** | **`0.615`** | **`8.73%`** (`48×`!) |
| **`charm_multi_trk`（合并多迹 charm）** | `516` | **`2.65`** (`100%`) | **`1.88 MIP`** (`63.18%`) | **`2.00 × 2.00`** | **`0.600`** | **`8.91%`** |
| **`em_multi_trk`（合并 EM/$e^+e^-$）** | `10,125` | **`2.86`** (`100%`) | **`2.05 MIP`** (`68.48%`) | **`2.08 × 2.08`** | **`0.596`** | **`10.68%`** |
| **`48a9e3d PixDark=1e-5` 暗噪** | **`16,489`** 原始 (`~8,245` 旧版双 ENC)/例 | **`1.00`** (`0.00%`) | **`0.1169 MIP`** (`0.000360 MeV`, `0.00%`) | **`1.00 × 1.00`** | **`1.000`** | `0.00%` |

3. **`10 μm` 零磁场薄硅单平面测角否定证明 `[Fact]`**：实测 `Front30` $\tau$ 带电子体极角中位 **`θ = 18.1 mrad`**（`P90 = 73.5 mrad`），穿过 `10.0 μm` 硅的几何横向扫掠仅 $\Delta x_{\text{geom}} = 10\,\mu\text{m}\cdot\tan\theta = \mathbf{0.18\,\mu\text{m}}$（P90 仅 **`0.74 μm = 0.035 px`**）。因此单平面 2D 电荷形态**不承载前向径迹角度或 $p_T$ 信息**；2D 像素邮票网络必须由宏观多平面/量能器簇射轴做 FiLM 条件调制，严格聚焦于**亚像素质心、异方差误差标定、多峰拆簇与 `<20 μm` 同像素 `2× MIP` 重叠识别**。

---

## 4. 统一 `Engine 0 (Pinpoint-FullPix-Frontend)` 架构（收敛 `P0-PixA/B/C/D`）

为避免架构冗余，将四项 Priority-#1 全像素提案正交整合为嵌入 `PinpointGen6UnifiedNet` 最前端的单一原生全像素硅微顶点引擎 **`Engine 0`**（总计 `~7.25M` 参数，受 4 个独立正交因果分支开关 `Branch P0-A/B/C/D` 控制）：

### 4.1 四大子引擎职责、精确公式与模块汇总

| 子引擎与来源分支 | 核心模块与参数量（`Gen6-M` 档） | 核心数学与物理机制 | 精确接口与解决的致命瓶颈 |
| :--- | :--- | :--- | :--- |
| **`Engine 0A-1`: 解耦去暗噪与跨平面无真值标定 (`Branch P0-C`)** | `PinpointEDmambaGate` (`86.4K`, `<2.5 ms/evt`, `0.24 GFLOPs`) + `SRD-PixelJEPA/MAE` 预训练头（部署 `0` 参数） | • **层内 `Spatial-SSM` (`Morton2D` 序)** 保护 `0.12–0.24 MIP` 真实 `3.0 μm` 扩散边缘像素；<br/>• **物质预算 $\Delta X_0(l,l+1)$ 调制双向 `Depth-SSM` (`Hilbert2D` 射线序)** 沿 15 层救回低 Landau 共线真迹并剔除全部 **`16,489` 个 `48a9e3d` 原始无噪暗击中**（及旧版双 ENC `~8,245` 场景）与高荷固定热像素；<br/>• **零真值 `Cross-Plane SRD` 盲层自监督定理**（克服 `dbbdb51` `95.6%` 单像素导致层内 2D 盲点失效的缺陷）；<br/>• **100% 全像素前端 `SRD-PixelJEPA/MAE` 预训练**：在线零泄漏重算锚点，异方差重尾 Laplace 重建地板降至 **$\sigma_{\min} = 2.0\,\mu\text{m}$**（较 Stage 328 `675 μm` 提升 `337×`！）+ `7×7` 电荷形态填补 + 推理期零真值 **6D 跨层微米拐折惊喜度**。 | 根除 `48a9e3d PixDark=1e-5` 造成的 `40.3%–76.3%` $\tau$ 簇损失；在 `>99.7%` 信号保留率下保住 `3.60 μm` 扩散质心；终结微顶点分支 `0%` 预训练历史。 |
| **`Engine 0A-2`: 逐行对齐 `PixelSD.cc` 的可微 CMOS 数字化共训 (`Branch P0-D`)** | `DiffCMOSSensorAugmentor`（**`0` 部署参数**，`~1.1 ms/step`） | • 纯 PyTorch `torch.special.erf` + 稀疏 `scatter_add_` 精确复现 `PixelSD.cc:116-170` 的 `3×3` 误差函数电荷扩散、同 `PixelUID` 线性叠加（复现 `35 μm` `84.4%` 合并率与 `<20 μm` `2× MIP`）、ENC 噪声与直通阈值；<br/>• **Provenance 单次扩散与单次 ENC 硬守卫**：读取只读标志 `sim_diffusion_um`（`dbbdb51=0.0`, `48a9e3d=3.0`）仅注入正交差值 $\Delta\sigma = \sqrt{\max(0, \sigma_{\text{target}}^2 - \sigma_{\text{sim}}^2)}$，杜绝二次扩散膨胀至 `4.24 μm`，同时 `mc_provenance_id==1` 跳过离线二次 ENC；<br/>• 双数字化视图表征/PV 一致性正则 $\mathcal{L}_{\text{CMOS-inv}}$。 | 根治“纯 `dbbdb51` 训练误学 `n_pix>=2` 即多迹捷径、部署至 `48a9e3d`/实测暴跌 `30%–60%`”的传感器域偏移灾难，零需重新生产百万 Geant4 事例。 |
| **`Engine 0B`: 无损 `R3` 全像素编码、MDN 拆簇与中央凹视网膜 (`Branch P0-A`)** | `SmartPixStampNet` (`0.32M`) + `PA-FlatFormer` (`2.85M`) + `RayShearedFovealDeepCore` (`1.15M`)，合计 `4.32M`（100% 纯 PyTorch，零 `spconv`） | • **精确硬件节距锁死** `0.020800 × 0.022800 mm` + 无截断 `R3` 双表（精确 `14 B/cl` 全形态主表含 `sig_cr_q` + `n_pix>=2` 变长原像素副表，盘上仅存事例级 `ev_raw_ptr (0.02 GB)`、批内 `cumsum` 导出 `cl_raw_ptr` 省 `8.89 GB`）；<br/>• **`SmartPixStampNet`**：重构 `7×7` 原生像素邮票（`145.6×159.6 μm`），FiLM 注入宏观簇射轴（**零单平面测角头**），置换不变 3 模高斯混合 NLL 拆分为最多 3 个亚像素子假说（`3.6–6.0 μm`）+ SPD 异方差协方差 $\hat{\boldsymbol{\Sigma}}_{i,m}$（底限 `2.8/3.0 μm`）+ `2× MIP` 重叠概率；<br/>• **`PA-FlatFormer`**：无截断等组 $W=64$ 交替四轴排序（$t_x$-射线、移位 $t_y$-射线、层内 2D Morton、极坐标膨胀）+ 连续微米-毫米对数波矢 **`4D-nD-RoPE`**（$\lambda \in [10\,\mu\text{m}, 250\,\text{mm}]$）；<br/>• **`Ray-Sheared Foveal-DeepCore`**：GPU 在线沿 Top-4 候选核心射线斜率剪切光栅化 **`4 × 6 × 2 × 64 × 64`** 原生 `20.8×22.8 μm` 立体窗（`1.331×1.459 mm`），由按 Highland 半径扩张的 2.5D ConvNeXt 直视分叉像素脊线并双线性反采样回逐点 token。 | 彻底清除 `4096/2048/384/64/512` 全部五重截断、`2 mm` FISTA 误杀与 `9.748 mm` Stream B 混池；在首层解析 `15–55 μm` 合并 3-prong $\tau$/Charm/$e^+e^-$。 |
| **`Engine 0C`: 去地板 `FP64` 微顶点、材料感知 Kink 图与微-宏桥接 (`Branch P0-B` + `Branch P0-D`)** | `TripletKinkGNN + SigmoidMaskFormer` (`1.95M`) + `Floorless FP64 NDIVE-Billoir-v2` (`0.50M`) + `IPT-Spec Collimator` & `Split-MCS-UOT` & `CalMicroTopologyPredictor` (`0.39M`)，合计 `2.84M` | • **废除 `150 μm` 地板与 `p=8 GeV` 硬编码窗**：耦合 `[0.5, 2500] GeV` 能量后验 $(\hat{\mu}_E, \hat{s}_E)$，以 $\mathbb{E}[E^{-2}] = e^{-2\hat{\mu}_E + 2\hat{s}_E^2}$ 驱动精确分段层叠积分 $J_{\text{stack}}(z_0, z_p)$，仅留 $\sigma_{\text{reg,min}} = 2.5\text{–}3.2\,\mu\text{m}$ 物理底噪（降 **`47×–60×`**），规范 **`9` 顶点/Kink 槽**（`1 PV + 5 SV + 3 1p-Kink`，`W-int` 由逐槽材料密度头标记），高能端直达 **`5.7–9.1 μm`** 极限且保 `9/9 PV Pulls`；<br/>• **共享击中四态三元组线图 (`ETX4VELO`)**：允许分叉径迹合法共享合并像素根或同母簇 MDN 子节点，四态分类 `[straight, weak_kink, brem_W_scatter, fake]` 接非互斥 `Sigmoid` **64 径迹槽**；<br/>• **周期材料密度 $X_0(z)/\lambda_I(z)$ 感知 1-Prong Kink 似然 $\Lambda_{\text{mat}}^{\text{kink}}$**：`FP64` 异面线交点纵向精度 `< 1 mm` $\ll 5\text{ mm}$ 钨板厚，精准分离钨核散射与空气/闪烁体间隙弱衰变；<br/>• **跨探测器微-宏桥接**：拆分多叉 + `2× MIP` 转换对驱动 `Split-MCS-UOT`（54 站强子穿透 vs 早期 $\pi^0$ 转换）；无散射 **`IPT (12..14)`**（三平面 OLS **`0.091–0.155 mrad`**，Y 弯曲面 `0.100/0.155 mrad`）缝合涂抹后 `0.57 T` 磁谱仪；全像素 `Front30/Interm150 → ScintOnly` 特权 `LUPI` 惠及 `75.7%` 无硅事例。 | 释放被 `150 μm` 地板活埋的 `86.7%` 1-prong $\tau$（`3–10σ`）与 `4.9 mrad` Kink（`8.6–10σ`）；复活被 `2048` 截断砍掉的 `Interm150` 与 `IPT` 全部 15 层硅信息。 |

### 4.2 分子系统物理增益归因预期（`Front30` / `Interm150` / `IPT+InBore` / `ScintOnly`）

| 探测子系统（`2.55M` 占比） | 解锁的原生全像素物理信号 | 预期重建与鉴别增益 `[Hypothesis]`（待 `Gen6-Val-Dev r==11` 实测） |
| :--- | :--- | :--- |
| **`Front30_obs` (`Planes 0..5`)**<br/>`86,112` 例 (`3.38%`) | 消除 `150 μm` 地板释放 `24.7 μm` 1p-$\tau$（`0.16σ → 3–10σ`）与 `4.9 mrad` Kink；`SmartPixStampNet` + `Foveal-DeepCore` + `Triplet-Kink GNN` 解析 `<55 μm` 3-prong $\tau$/Charm 并消除 `2 mm` FISTA 误杀；`DiffSensor + EDmamba` 免疫 `PixDark=1e-5` | `Front30 PV XY` 中位误差从 `157 μm` 压缩至 **`35–65 μm`**（维持 `9/9 Pulls`）；`Front30 T@1%` 从 `30.35%` 向 **`42%–48%`** 推进（大幅收窄距 `E2-I` `54.77%` 的 `24.4 pp` 缺口）；`Front30 T@0.1%` 推向 **`23%–28%`**；`W184 Charm AUROC` 突破 **`0.89+`** |
| **`Interm150_obs` (`Planes 6..11`)**<br/>`2,088` 例 (`0.08%`) + 长飞行尾迹 | 废除 `max_pix=2048` 截断 + 修复 `e2_interm [:18]` 失明，恢复全部 `Plane 6..11` 击中，捕捉 $>280\text{ GeV}$ 像素主导穿透径迹与 `L_3d > 30 mm` 超高能长飞行 $\tau/D^\pm$ | `Interm150_obs` PV 分辨率改善 **`35%–50%`**、`T@1%` 提升 **`+6.0 ~ +10.0 pp`**；高能端（$E_{\text{vis}} > 800\text{ GeV}$）长飞行 $\tau$ 相对召回提升 **`+8% ~ +14%`** |
| **`IPT` (`Planes 12..14`) + `InBore-Muon`**<br/>`530,568` 例 (`20.82%`) | 复活纯空气隙 3 层 `IPT`（`0.0002 X_0`），以 **`0.091–0.155 mrad`**（Y 弯曲面 `0.100/0.155 mrad`）零散射入口矢量锚定诚实 `17/580 μm` 涂抹后的 `0.57 T` 磁谱仪 | `>1 TeV` 缪子相对动量误差收窄 **`25%–42%`**，OS dimuon 电荷错判率降 **`>50%`**；`InBore-Muon_obs T@1%` 净增 **`+2.5 ~ +4.5 pp`**，直接拉升全靶 `2t Z0_sys` |
| **`ScintOnly_obs`**<br/>`1,929,350` 例 (`75.72%`) | 通过 `Full-Pixel → ScintOnly` 前景特权蒸馏（`CalMicroTopologyPredictor`, `24K` 参数），把全像素解析的叉数、早期 $\pi^0$ 转换与横向微顶点偏心矩传导至纯量能器流 | 推理零额外硅算力，额外贡献 **`+1.5 ~ +3.0 pp`** `ScintOnly T@1%` |

---

## 5. 全像素存储、显存与 GPU 算力包络实测（`2.55M Dev-Train`）

基于 `dev_train_index.parquet` 全量 `2,548,118` 事例（无截断总簇数 **`1.111 × 10⁹`**，均值 `435.8` 簇/事例；活性 `Front30_obs + Interm150_obs` 仅 `88,200` 例、占总簇数 `14.0%`）实测各表示方案的资源包络（`[Fact]`）：

| 表示方案 | 全量 `2.55M` EOS 未压缩 `mmap` 空间 | 仅 `F30+Interm` 活性硅空间 | `B=128` 活性压缩 (`N_act≈32`) 硅主干 VRAM | 硅编码算力 (`GFLOPs / 活性事例`) | 工程与物理裁决 |
| :--- | :--- | :--- | :--- | :--- | :--- |
| **R0. 现行 Gen5 截断簇 CSR** (`8 B/cl`, `4096→2048`) | `8.88 GB` obs (`14.44 GB` 含真值) | `1.25 GB` obs | `~0.60 GB` | `~1.1` | 严重有损：丢 `20.6%–74.7%` $\tau$ 簇、无 2D 形态、`9.75 mm` 模糊 |
| **R1. 全原始像素无截断 CSR** (`7 B/pix`: `plane u8, row u16, col u16, edep f16`) | `dbbdb51`: **`8.32 GB`** obs<br/>`48a9e3d` 暗噪安全: **`12.67 GB`** obs<br/>未过滤 `PixDark=1e-5`: **`306.8 GB`**（单 ENC 原始 `16,489` 暗点）/ **`159.7 GB`**（旧版双 ENC `~8,245` 暗点）（均不可行） | `dbbdb51`: **`1.17 GB`** obs<br/>`48a9e3d` 暗噪安全: **`1.78 GB`** obs | 变长打包 $\mathcal{O}(N\cdot W)$ (`W=64`): `~1.6–2.4 GB`（$\mathcal{O}(N^2)$ 在 `N=4096` 单层即 `4.3 GB` OOM） | `5.7–8.6` | 100% 原始无损，但强制要求前置暗噪过滤以防 `160–307 GB` 磁盘爆炸 |
| **R2. 无截断全形态簇 CSR (`14 B/cl` 含 `sig_cr_q`) + 变长 `n_pix>=2` 原像素副表 + 事例级 `ev_raw_ptr (0.02 GB)`** | 主表 `15.55 GB` obs（含真值 `21.10 GB`）+ 副表 `0.86 GB` (`dbbdb51`) / `9.02 GB` (`48a9e3d`) = **`16.41–24.57 GB` obs**（**含真值 `21.96–30.12 GB`**） | **`2.30–3.44 GB` obs**（含真值 **`3.07–4.22 GB`**，可常驻节点内存 / NVMe） | $\mathcal{O}(N\cdot W)$ `PA-FlatFormer` (`~1.15 GB`) + `SmartPixStampNet` (`0.05 GB`) + `EDmamba` (`0.32 GB`) ≈ **`~1.5 GB`** | **`~5.4`** | **100% 数学无损等价于 R1**（1-pix 簇即原像素；批内即时 `cumsum` 推导 `cl_raw_ptr` 省 `8.89 GB`），且 `48a9e3d` 下点云 token 少 `1.63×` |
| **R3（推荐旗舰）. R2 + 在线 GPU 射线剪切 `4×6×64×64` 中央凹光栅化** | **同 R2：`16.41–24.57 GB` obs（`21.96–30.12 GB` 含真值；`0.00 GB` 额外磁盘！）** | **同 R2 (`2.30–3.44 GB` obs / `3.07–4.22 GB` 含真值)** | **`~1.55–2.00 GB`** 硅系统峰值（整模 `< 8.5 GB`，完美适配 **`MIG 1g.12gb` 与 `T4 16GB`**！） | **`~5.80`** 硅总算力（摊至全批 `B=128` 仅 **`0.6–1.4 GFLOPs/事例`**） | **最优精度/效率帕累托前沿**：零截断连续微米几何 + 2D MDN 拆簇 + 6 层原生 `20.8 μm` 立体视觉 + 去地板微顶点 |

---

## 6. 强制性训练前全新独立子代理逐行代码与物理审计宪章（`Gate-0 / G1–G7`）

> **核心工程治理红线（零豁免，硬阻断所有训练启动）**：
> **在任何 Gen6 训练作业（无论 Phase-0C、Phase-1、Phase-2、小规模 Pilot 消融，还是 HTCondor / Kubeflow 集群任务）启动之前，每一个新增或修改的源文件（C++ 提取器、Python 数据加载器、PyTorch 编码器/融合层/损失函数/训练器/评估脚本与 YAML 配置）必须由一个全新的、独立的、零共享上下文的子代理（Fresh Subagent）从第 1 行逐行通读至文件末尾（Line 1 to EOF），并逐字对照官方 `Pinpoint_G4` 源码、官方样本生产管线及同仓兄弟模块完成 7 项门禁（`G1–G7`）书面签署并落盘 `pre_train_audit_signoff.json`。**

### 6.1 为什么自动化单元测试是必要条件、但绝非充分条件？

Gen5 架构审计留下的全部惨痛教训（`[Fact]`）——`rn_la_and_stage2.py:1144` 静默 `max_pix = 2048` 腰斩 `20.6%–76.3%` 真 $\tau$ 簇、`geometry_p0.py:455` 用 `det_w/nx` 引入 `+9.6/+11.2 μm` 节距漂移、`silicon_tracker.py:1265` 硬加 `+0.0225 mm² (150 μm)` 方差地板、`extract_tracklets_gpu` 写死 `p = 8 GeV` 宽窗、`Stream B` 用 1D 线性键造成 `9.748 mm` 混池、`48a9e3d` 二次 SiPM 饱和压顶至 `9,102.5 PE` 及 `fast_rdf_extractor.hpp:1160` 离线二次 ENC、`calorimeter_desat.py:1293` 读错字典键令 3D `pmu_xy` 永久归零、`e2_interm` `[:18]` 失明后 `36` 站、以及 `T4` 软件模拟 BF16——**无一例外全部跑过了常规 shape 检查、smoke 测试与有限梯度测试**。测试只能覆盖实现者本人想到的失效点，唯独**脱离作者思维定势的全新独立子代理逐行代码+物理源头核验**才能在烧掉数百 GPU 小时之前拦截隐蔽的静默截断、物理常数错配与数据契约漂移！

### 6.2 独立子代理逐行审计执行规程与 `G1–G7` 硬门禁签署标准

1. **全新独立性约束（Fresh-Context Isolation）**：
   - 审计子代理必须为新启动会话，**严禁复用编写该代码的 coding agent 对话历史**；
   - 审计子代理必须对 `git diff` 覆盖的全部新增与改动文件执行**第 1 行至 EOF 完整逐行读取**，严禁跳过函数体、严禁轻信注释/docstring/PR 摘要；
   - 审计子代理必须直接打开并逐字核验 `/eos/home-x/xcheng/FASER/Pinpoint/Pinpoint_G4`（`geom.mac`, `DetectorConstruction.cc`, `PixelSD.cc`, `AnalysisManager.cc`）与 `src/analysis/flavour/gen5/` / `gen6/` 兄弟模块中的共享键名、张量形状、物理单位与默认参数。
2. **七项零豁免硬门禁（`G1–G7`）**：

| 门禁编号 | 逐行代码与物理源头审计内容 | 强制量化通过标准（零豁免） |
| :---: | :--- | :--- |
| **`G1` 物理常数与 `Pinpoint_G4` 逐字对齐** | 逐行核查像素节距硬锁 `0.020800 × 0.022800 mm`（禁止 `det_w / nx`）；Provenance 门控 Z 修正、单次 SiPM 饱和、**单次像素 ENC 守卫（`mc_provenance_id==1` 跳过 `fast_rdf_extractor.hpp:1160` 离线二次 `10 e-` ENC）**及 `sim_diffusion_um` 单次 `erf` 扩散守卫；SCT `17/580 μm` 涂抹 + `0.1 mm` 去重与非零 3D `(pmu_x, pmu_y, pmu_z)`。 | 边缘像素坐标误差 **`== 0.00 μm`**；`48a9e3d` 饱和、扩散与 ENC 零二次叠加。 |
| **`G2` 零静默截断与零暗噪挤爆** | 逐行扫描 `C++` 提取器 → `mmap` 缓存 → `DataLoader` → `Encoder` 全链路，核查不存在隐式默认切片（`[:2048]`, `[:4096]`, `max_points=384`, `max_per_plane=64`, `256+256`, `top_k=20`）；对 `48a9e3d` 全部 **`16,489` 个无噪 `0.000360 MeV (0.1169 MIP)` 原始暗像素**（及旧版双 ENC `~8,245` 场景）执行注入压力测试。 | `<= 35,000` 簇事例截断率 **`== 0.00%`**；暗噪注入下真 `1.0 MIP` $\tau$ 簇保留率 **`> 99.5%`**（`EDmamba` 目标 `> 99.7%`）。 |
| **`G3` 原生 `20.8 μm` 保持、无地板与 `10 μm` 物理诚实性** | 逐行审查全部空间池化、网格化与几何拟合算子：确认无 `>100 μm` 硅栅格（无旧 `2 mm` FISTA）、无 1D 跨区混池（无旧 `9.75 mm` Stream B）、无写死 `p=8 GeV` 窗、无 `>20 μm` 人为方差地板（无旧 `150 μm` Billoir 地板）；确认 `SmartPixStampNet` 无单平面薄硅入射角伪回归头。 | 合成 `100 GeV` 单径迹 2 平面反推 IP 误差实测 **`< 12.0 μm`**（`48a9e3d` `< 7.5 μm`）；零单层测角头。 |
| **`G4` 零真值泄漏与零掩码泄漏** | 逐行核查 `Gen6ObservableBatch` 与 `forward()` 零读取任何真值键、`rn_log_u7` 或 `pos_idx`；验证 `SRD-PixelJEPA` 遮蔽层在线重算锚点与路由、`Full-Pixel → ScintOnly LUPI` 学生流物理剥离全部硅张量。 | `Gate-A` 篡改差 **`== 0.0`**；掩码篡改差 **`== 0.0`**；`LUPI` 学生篡改硅输入差 **`== 0.0`**。 |
| **`G5` 封存红线、$K=5$ OOF 隔离与单事例 `i.i.d.`** | 逐行核查 `Gen6SealAuditGuard` 硬锁 `r>=16, r==15, r==12\Tune2k, r==13\Tune6k` 及 `r==14` 零真值列；确认 OOF 折交集为空；静态审计全模型 0 `BatchNorm`、0 批分位数路由。 | `seal_violations == 0`；`oof_overlap == 0`；`B=1 vs B=128` 实测 `i.i.d. max_diff <= 1e-5`。 |
| **`G6` 数值精度、硬件 AMP 与计算图健康** | 逐行核查 `is_bf16_supported(including_emulation=False)`（防 T4 退化）；`NDIVE-Billoir-v2` / `Kink` / `Skew-DCA` / `INFERNO-v2` 锁 `FP64`，Sinkhorn / 光锥 `Cl(1,3)` 锁 `FP32`；训练步 `.item()`/`.any()` 同步 `== 0`；实跑 `N=64` 真实活性事例 20 步过拟合检验。 | 同步次数 **`== 0`**；全部子模块梯度非零无饱和；Stage-2 主任务漂移 **`== 0.0`**。 |
| **`G7` 算力/VRAM 实测与审计清单签署** | 在正式作业前实跑 `FlopCounterMode`、峰值 VRAM（目标 `< 10 GB` 适配 `MIG 1g.12gb`）、实测吞吐与 `StressGen6-Realistic`，连同 `git_sha`、被审计文件精确行号范围、随机种子及配置 SHA-256 写入审计签署报告（存于结果目录 JSON）。 | `0` 未解决阻塞项，独立子代理书面签署后方可解锁训练提交。 |
