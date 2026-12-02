# Stage 339 报告：Pinpoint-Gen6 Priority #1 原生 `20.8 × 22.8 μm` 全像素分辨率深度研究与强制训练前独立子代理审计治理

**盲法与封存合规声明（`Gen6SealAuditGuard` — 纯只读审计与研究规划阶段，零训练作业）**：本阶段承接 Stage 338（[2026-12-02_stage338_pinpoint_gen6_research_blueprint.md](./2026-12-02_stage338_pinpoint_gen6_research_blueprint.md)），专项开展 **Priority #1 全像素分辨率利用深度研究** 与 **强制性训练前独立子代理逐行代码/物理审计治理（`G6-Audit / G1–G7`）** 定型。全程严格执行**只读审计**，未提交任何 GPU 训练、HTCondor 或 Kubeflow 作业；实证数据严格限定于已批准的 **`Dev-Train (r_mod20 in 0..9)`**（`dev_train_index.parquet` 全量 `2,548,118` 事例及官方 Bonn `MC 10085–10088` `r=0..5` 原始 ROOT `12,000` 事例）与官方 `Pinpoint_G4`（`dbbdb51` / `48a9e3d`）及 `PinpointAnalysis` 源码。对永久封存集 **`Cal-A (r=16..17)`、`Cut-B (r=18..19)`、`Confirm (shards/100..149)`、`sealed_truth_meta/`** 与原始 `r == 15` 预测文件保持 **0 次访问**（`seal_violations = 0`）。全套升级后的 Gen6 交付物（`01`–`08`、`fig1`–`fig5`）落盘于 [roadmap/gen6/README.md](../roadmap/gen6/README.md)。

**认识论与未测量标签规范**：严格区隔 **`[事实 / Observed fact]`**（`Pinpoint_G4` / `gen5` 源码、原始 ROOT 与 `r=0..9` 实测、实时核验文献指标与 Python 复核分数）与 **`[假设 / Hypothesis]`**（面向 Gen6 `Engine 0` 与 `Engines I–III` 的性能预期、算力估算与发表规划）；所有尚未实机训练的 Gen6 精度、吞吐与封存集指标一律标注为 **`未测量`**。

---

## 阶段目标

在 Stage 338 蓝图基础上，针对用户提出的最高优先级科学问题与工程治理要求，完成四项核心验收目标：

1. **原生 `20.8 × 22.8 μm` 全像素物理信息极限与 E5-0B 逐级损失实证审计**：从 `Pinpoint_G4` 源码与原始 ROOT `Hits/pixelHits` 出发，精算 Highland MCS vs 像素节距的真实物理体制，量化 E5-0B 每一级管线的空间分辨率劣化倍数与真 $\tau$ 簇损失率，并明确 `10 μm` 无磁场薄硅的真实物理边界（禁止盲目套用厚硅单平面倾角回归）。
2. **2022–2026 全像素、团簇拆分、超稀疏 3D 与单像素去噪文献实时核验整合**：补充调研并逐条核验 HEP 与跨学科全像素前沿文献，无冗余并入 [02_comprehensive_literature_review.md](../roadmap/gen6/02_comprehensive_literature_review.md)（Direction P0）。
3. **Priority #1 全像素架构（`Engine 0`）与 16 项提案体系化收敛重排**：针对实测瓶颈设计 4 项原创全像素提案（`P0-PixA/B/C/D`），在无损 `R3` 存储与 `< 2.5 GB` 显存约束下升级 `PinpointGen6UnifiedNet`，以统一 9 维标尺重新量化排序全部 16 项提案并核算更新后的四阶 GPU-h 预算。
4. **确立零豁免的强制性训练前独立子代理逐行代码与物理审计制度（Hard Gate `G6-Audit / G1–G7`）**：明确规定自动化单元测试是必要但绝非充分条件，强制要求在任何训练作业提交前，由全新独立子代理从 Line 1 至 EOF 逐行核验全部新增/修改代码与官方 `Pinpoint_G4` 及仓库兄弟模块的逐字一致性。

---

## 工作内容

1. **全像素物理与源码深度审计（Deliverable 8 & 更新 Deliverable 1）**：
   - 逐行比对 `Pinpoint_G4` (`dbbdb51` vs `48a9e3d`) `geom.mac`、`DetectorConstruction.cc`、`PixelSD.cc`、`AnalysisManager.cc` 与 `src/analysis/flavour/gen5/` 全链路，在 `2.55M` `Dev-Train` 索引与 `12,000` 原始 ROOT 事例上完成 Highland MCS、IP/Kink 分辨率、3-prong 合并概率、簇形态学、逐级截断率及 `R0–R3` 存储/显存/FLOPs 实测，发布专题报告 [08_full_pixel_resolution_study.md](../roadmap/gen6/08_full_pixel_resolution_study.md) 并在 [01_current_architecture_and_bottleneck_audit.md](../roadmap/gen6/01_current_architecture_and_bottleneck_audit.md) 增补全像素分辨率毁灭台账。
2. **Direction P0 全像素前沿文献实时核验与去重整合（更新 Deliverable 2）**：
   - 实时核验 2014–2026 年 16 组全像素核心文献（含 6 篇 2025–2026 最新 arXiv ID 逐字复核），去重保留 **13 组新条目（`P0-1..P0-13`）** 并交叉增强既有 `A17 (PoLAr-MAE)`、`C7 (HEPT + ML4PS 2510.07594 + HEPTv2 2606.20437)` 与 `C11 (MaskFormer PRX)`，将 [02_comprehensive_literature_review.md](../roadmap/gen6/02_comprehensive_literature_review.md) 扩充为 **83 组去重 10 字段条目（覆盖 120+ 篇实时核验文献）**。
3. **Priority #1 `Engine 0` 提案、统一架构升级、可视化图表与工程规范（更新 Deliverables 3, 4, 7 & 新增 `fig5`）**：
   - 在 [03_candidate_research_proposals.md](../roadmap/gen6/03_candidate_research_proposals.md) 置顶 Part 0 新增 `P0-PixA/B/C/D` 四项 15-字段提案（共 16 项）；在 [04_proposed_gen6_architecture.md](../roadmap/gen6/04_proposed_gen6_architecture.md) 提升 **`Engine 0`（原生 `20.8×22.8 μm` 全像素前端）** 驱动 `Engines I–III`；在 [generate_gen6_figures.py](../roadmap/gen6/scripts/generate_gen6_figures.py) 新增并视觉验收 [fig5_full_pixel_resolution_pipeline.png](../roadmap/gen6/figures/fig5_full_pixel_resolution_pipeline.png)；在 [07_implementation_ready_technical_design.md](../roadmap/gen6/07_implementation_ready_technical_design.md) 置顶 **Section 0 `G1–G7` 训练前审计阻断规程**、补全 `R3` 提取器与 `Engine 0` 全模块编码规范及第 6 套测试套件 `tests/test_gen6_full_pixel_resolution.py`。
4. **实验路线图、16 项提案精确重排与总索引同步（更新 Deliverables 5, 6 & `README.md`）**：
   - 在 [05_controlled_experimental_roadmap.md](../roadmap/gen6/05_controlled_experimental_roadmap.md) 嵌入跨全周期的 **Hard Gate `G6-Audit (G1–G7)`** 与 Priority #1 `Engine 0` 并行 Pilot 轨（`Pilot-0A/0B/0C/0D`），核定更新后的 **`~340 GPU-h`** 四阶算力预算与 `~51–63 GB` 无损 `R3` EOS 空间；在 [06_prioritisation_and_publication_strategy.md](../roadmap/gen6/06_prioritisation_and_publication_strategy.md) 以 Python 精确至 `0.0001` 重算全部 16 项提案加权分值并增设旗舰 **Paper P0**；同步更新总索引 [roadmap/gen6/README.md](../roadmap/gen6/README.md)。

---

## 详细数据

### 1. 官方 `Pinpoint_G4` 全像素物理体制与 `10 μm` 薄硅边界实测 `[事实 / Observed fact]`

| 物理量 / 审计指标 | 实测精确数值与单位 | 来源与物理含义 |
| :--- | :--- | :--- |
| **原生像素几何与总量** | **`20.8000 × 22.8000 μm`**、`10.0 μm` 厚 `G4_Si`（`B = 0.0 T`）；`12,788 × 8,596 × 15` = **`1,648,884,720`** 像素（`6 Front + 6 Interm + 3 IPT`）；`+X/+Y` 物理死边 `9.60 / 11.20 μm` | `Pinpoint_G4` `geom.mac:6..38`, `DetectorConstruction.cc:435-436,949-959`；`Hits/pixelHits` **100% 无损落盘** |
| **高能 $\tau$ 动量谱与 1-模组 MCS** | `Front30_true` $\nu_\tau$ 中位 $E_\nu = 644.9\text{ GeV}$、$E_\tau = 315.5\text{ GeV}$、带电子体中位 **`61.3 GeV`**（`P25=28.0, P75=181.0 GeV`）；1-模组 `Front30`（`2.967 X_0, 30.010 mm`）MCS 在 `61.3 GeV` 仅 **`7.3 μm`**（`100 GeV` 仅 **`4.5 μm`**；$E > 21.5\text{ GeV}$ 即 `< 20.8 μm` 节距，$E > 74.7\text{ GeV}$ 即 `< 6.00 μm` 单像素 RMS） | 超过 **`75%`** 的 $\tau$ 带电子体处于**像素节距主导（pixel-pitch limited）**而非钨板 MCS 主导区 |
| **2 平面理论 IP 与 Kink 分辨率** | `100 GeV` 径迹理论 $\sigma_{d_0}$ = **`8.7 μm`**（`dbbdb51` 单像素 RMS `6.00 μm`） / **`5.8 μm`**（`48a9e3d` `3.0 μm` 扩散，`53.33%` MIP 扩散至 `n_pix >= 2`，X-RMS **`6.00 → 3.86 μm`**）；1-prong Kink 角误差 **`0.47 mrad`** | 中位 `24.7 μm` 1-prong $\tau$ $d_0$（`86.7% < 150 μm`）为 **`3–10σ`** 信号；中位 `4.9 mrad` 拐折为 **`8.6σ`** 信号 |
| **3-Prong 合并簇与 `dE/dx` 重叠** | `Front30_true` 3-prong $\tau$ 第 1 硅面带电子体最小间距中位 **`54.6 μm`**（`33.3% < 25 μm`, **`50.0% < 50 μm`**）；两 MIP 相距 `25 / 35 / 50 μm` 的 8-连通合并率：`dbbdb51` **`92.8% / 54.1% / 3.3%`**、`48a9e3d` **`100.0% / 84.4% / 20.7%`**；合并 $\tau$ 簇中位 `edep = 1.98 MIP`、双峰率 `8.73%`（单迹 `0.18%` 的 `48×`） | 丢失 2D 像素戳与簇形态学将永久坍缩近距多叉衰变与 `<20 μm` `2× MIP` 重叠信号 |
| **`10 μm` 零磁场薄硅硬边界** | `Front30` $\tau$ 子体实验室极角中位 $\theta = 18.1\text{ mrad}$（P90 `73.5 mrad`）；穿行 `10 μm` 硅几何横向扫掠仅 **`0.18 μm`**（P90 **`0.74 μm` = `0.035` 像素**） | **严禁单平面回归径迹倾角/$p_T$**；2D 戳网络专攻亚像素质心、2/3-径迹拆簇、`2× MIP` 标记与暗噪剥离 |
| **`48a9e3d` 单像素暗噪体制** | `48a9e3d:PixelSD.cc:191-224` 在 ENC 环之后直接注入全部 **`16,489`** 个无噪单像素暗击中/事例（每层 `1,099.3`，精确 `edep = 0.000360 MeV = 0.1169 MIP`、零展宽，全部进入 ROOT）；仅旧版 `fast_rdf_extractor.hpp:1160` 无条件再加一次离线 `10 e-` Double-ENC 时才砍半为 **`~8,245`** 个（截断半正态 `>= 0.117 MIP`，与 `1.0 MIP` 分离 `> 6σ`） | Gen6 单次 ENC 守卫下 Stage-0 面对全部 `16,489` 暗像素（未过滤 `R1 = 306.8 GB` vs 旧 Double-ENC `159.7 GB`），必须前置过滤以防溢出 |

### 2. E5-0B 逐级像素分辨率毁灭与真 $\tau$ 簇截断损失实测台账 `[事实 / Observed fact]`

| 管线环节与精确源码位置 | 有效横向分辨 (`μm`) / 劣化倍数 | 真 $\tau$ 簇损失率 (`Front30_true`, 清洁 / `48a9e3d PixDark=1e-5`) | 核心代码根因 |
| :--- | :---: | :---: | :--- |
| **S0. 官方 ROOT `Hits/pixelHits`** (`AnalysisManager.cc:221-241`) | **`20.8 μm`** (`6.00 / 3.86 μm` RMS) / `1×` | **`0.00%`** / **`0.00%`** | 100% 原始无损落盘 |
| **S1. C++ 8-连通提取与量化** (`fast_rdf_extractor.hpp:1142`, `geometry_p0.py:455`) | 边缘 **`+9.6 / +11.2 μm`** 漂移；合并簇单点坍缩 | **`4.66%`** / **`40.30%`**（`84.78%` $\nu_\tau$ 受损） | `N_MAX_CLUSTERS=4096`；丢弃全部 2D 像素戳与形态学；`det_w/nx` 节距 Bug |
| **S2. CSR 批加载静默腰斩** (`rn_la_and_stage2.py:1144`, `fast_csr_loader.py:400,527`) | 下游 `p4..14` 分辨率 = **`∞`** | **`20.57%`**（`p0..5`: `24.30%`） / **`76.29%` (`p0..5`)** | 隐蔽默认 `max_pix=2048` 切片直接砍掉下游平面（`Interm150` + `IPT`） |
| **S3. 锚点 KDE 与 FISTA 剥离** (`silicon_tracker.py:304-534`) | **`800 μm` / `2,000 μm`** (**`96×`**) | 密集 3-prong 被误标为 EM 核抑制 | `16×16` `2 mm` 粗栅格化 |
| **S4a. ACORN DML 边打分** (`ec2_spconv_lca.py:462-598`) | 丢弃点 **`∞`** | **`74.70%`**（`74.78%` 事例受损） | 硬截断 `max_points = 384` |
| **S4b. `extract_tracklets_gpu`** (`silicon_tracker.py:541-1009`) | **`388 μm`** 匹配窗 (**`19×`**) | **`74.21%`**（**`78.70%`** 事例至少 1 平面 `>64` 簇受损；注：`84.78%` 为 `S1 PixDark=1e-5 4096` 截断） | `max_per_plane=64` + 写死 `p=8 GeV` Highland 窗 + `min(dim=-1)` |
| **S4c. `DifferentiablePVSVFitter`** (`silicon_tracker.py:1265-1266`) | **`150 μm`** 硬方差地板 (**`17×`** 劣于 `8.7 μm`) | `96 → 20` 径迹 + 致盲 **`86.7%`** 1-prong $\tau$ | IRLS 强加 `+ 0.0225 mm²` 人工地板；`KalmanFG` 动量封顶 `120 GeV` |
| **S4d. `RawPixelPETMicroJetStreamB`** (`unified_spconv_moe_pvsi.py:967-1308`) | **`9,748 μm`** 中位混池 (**`469×`**！) | **`67.31%`**（`90.00%` 事例受损） | `256+256` 截断 + 1D 线性排序 `4:1` 硬池化（P90 `24.98 mm`, `4.48%` 跨层混池） |

### 3. 无损 `R3` 全像素表示存储、显存与算力包络 `[事实 / Observed fact]`

| 方案 | 全量 `2.55M` EOS 空间（未压缩 `mmap`） | 仅 `F30+Interm` 活性硅 | `B=128` (`N_act=32`) 硅主干 VRAM | 硅主干计算量 | 工程裁决 |
| :--- | :--- | :--- | :---: | :---: | :--- |
| **R1. 全原像素无截断 CSR** (`7 B/pix`) | `dbbdb51`: **`8.32 GB`** / `48a9e3d` 暗噪安全: **`12.67 GB`** obs（未过滤：`306.8 GB` 单次 ENC / `159.7 GB` 旧 Double-ENC） | **`1.17–1.78 GB`** (`R1` obs-only) | `~1.6–2.4 GB` | `~5.7–8.6 GFLOPs` | 100% 无损，须暗噪门控 |
| **R3. 推荐旗舰（无截断 `14 B/cl` 全形态簇 + `n_pix>=2` 原像素副表 + GPU 在线 `4×6×64×64` Foveal 窗）** | `Gen6-Train 2.55M` 硅 `R3`：**`16.41–24.57 GB` obs-only**（**`21.96 GB [dbbdb51]` / `30.12 GB [48a9e3d]`** 含真值）；`r<=14` 全探测器合计 **`~51–63 GB`**（较原 `~38 GB` 仅 `+12.7–24.6 GB`） | **`2.30–3.44 GB`** (`R3` obs-only，占 `16.41–24.57 GB` 的 `14%`) / **`3.07–4.22 GB`** (`R3` 含真值，占 `21.96–30.12 GB` 的 `14%`) | **`~1.45–2.0 GB`**（适配 `MIG 1g.12gb` & `T4 16GB`；主机 RSS `< 3.5 GB`） | **`~5.80 GFLOPs/活性例`**（摊至全批 `0.2–1.4 GFLOPs`） | **数学 100% 无损等价于 R1**，且 `48a9e3d` 下 token 数少 `1.63×`、零额外磁盘 |

### 4. Direction P0 新增 13 组核验文献、16 项提案 Python 复核总排名与 `~340 GPU-h` 预算

- **文献扩展（`83` 组去重条目 / `120+` 篇实时核验文献） `[事实 / Observed fact]`**：在 [02_comprehensive_literature_review.md](../roadmap/gen6/02_comprehensive_literature_review.md) 新增 Section 1B（`P0-1..P0-13`）：`ATLAS NN/MDN` (`1406.7690`, PoS 2019)、`CMS DeepCore` (`1910.08058`)、`CMS Smart Pixels` (`2312.11676`, `2406.14860`, `2510.06588`)、`LHCb ETX4VELO` (`2406.12869`, `2407.12119`, `2504.10255`)、`Belle II Kink Finder` (`2511.14171`, NIM-A 2026)、`SPINE+UQ` (`2102.01033`, `2411.09864`)、`OctFormer` (`2305.03045`)、`FlatFormer` (`2301.08739`)、`VoxelNeXt/SPFormer/FoveaTer` (`2303.11301`, `2211.15766`, `2105.14173`)、`PointTransformerX 3D-GS-RoPE` (`2604.24169`, CVPRW 2026 Acc.) & `nD-RoPE` (`2606.12146`, ICML 2026 Acc.)、`EDmamba/AEGNN` (`2505.05391`, `2203.17149`)、`SRDTrans/DeepCAD-RT` (`10.1038/s43588-023-00568-2`, `10.1038/s41587-022-01450-8`)，并无重复交叉增强 `A17 (PoLAr-MAE)`、`C7 (HEPT-Tracking 2510.07594 + HEPTv2 2606.20437)` 与 `C11 (MaskFormer PRX)`。
- **全部 16 项提案 9 维加权排序总表（Python 精确至 `0.0001` 复核，权重 `0.12/0.14/0.10/0.18/0.12/0.10/0.08/0.08/0.08`，既有 12 项分值零改动） `[事实 / Observed fact]`**：

| 排名 | 提案编号与代号 | 方向 / 引擎 | D1–D9 分值 | **加权总分 (/5.00)** |
| :---: | :--- | :---: | :--- | :---: |
| **#1** | **`P0-PixB`: `SubPixel-MicroVertex-KinkGraph`** | **Dir P0 (Engine 0)** | `5.0 / 5.0 / 5.0 / 5.0 / 4.5 / 5.0 / 4.5 / 5.0 / 5.0` | **`4.90`** |
| **#2 (并列)** | **`P0-PixA`: `Pinpoint-FoveaPix-SplitNet`** | **Dir P0 (Engine 0)** | `5.0 / 5.0 / 5.0 / 5.0 / 4.5 / 4.5 / 4.5 / 4.5 / 5.0` | **`4.81`** |
| **#2 (并列)** | **`P0-PixC`: `PixMorph-EDmamba & Cross-Plane SRD-PixelJEPA`** | **Dir P0 (Engine 0)** | `5.0 / 5.0 / 5.0 / 4.5 / 4.5 / 5.0 / 5.0 / 4.5 / 5.0` | **`4.81`** |
| **#4** | **`P0-PixD`: `DiffSensor-FullPix & Micro-to-Macro UOT-LUPI`** | **Dir P0 (Engine 0)** | `4.5 / 5.0 / 5.0 / 4.5 / 4.5 / 5.0 / 5.0 / 4.5 / 5.0` | **`4.75`** |
| **#5** | **P2: `MCS-UOT & PID-CoMM`** | Dir B (Engine I) | `5.0 / 5.0 / 5.0 / 5.0 / 4.5 / 4.5 / 4.0 / 4.0 / 5.0` | **`4.73`** |
| **#6 (并列)** | **P4: `Carpe-RN-Scale`** | Dir E (Engine II) | `4.0 / 4.5 / 5.0 / 5.0 / 5.0 / 5.0 / 4.5 / 5.0 / 4.0` | **`4.69`** |
| **#6 (并列)** | **D-2: `Spectral-Tail-HydraLoRA & Unbinned-INFERNO-v2`** | Dir D (Engine III) | `5.0 / 4.5 / 4.5 / 4.5 / 4.5 / 5.0 / 4.5 / 5.0 / 5.0` | **`4.69`** |
| **#8** | **C-2: `TopoDecay-MIParT`** | Dir C (Engine I) | `4.5 / 5.0 / 4.5 / 4.5 / 4.5 / 4.5 / 3.5 / 4.0 / 4.5` | **`4.45`** |
| **#9** | **C-1: `Pinpoint-HGPF-MaskNDIVE`** | Dir C (Engine I) | `5.0 / 5.0 / 4.5 / 5.0 / 3.0 / 3.5 / 5.0 / 3.5 / 5.0` | **`4.44`** |
| **#10 (并列)** | **D-1: `OrthoPLE-FAMO-WSD`** | Dir D (Engine II) | `4.0 / 4.0 / 4.5 / 4.0 / 5.0 / 5.0 / 4.5 / 4.5 / 4.0` | **`4.35`** |
| **#10 (并列)** | **P6: `DiffDigit-INFERNO`** | Beyond-5 (Engine III) | `4.5 / 5.0 / 4.5 / 4.0 / 3.5 / 4.0 / 5.0 / 4.5 / 4.5` | **`4.35`** |
| **#12** | **P1: `Pinpoint-SuperJEPA`** | Dir A (扩展 A) | `4.5 / 4.5 / 5.0 / 4.0 / 4.0 / 3.5 / 4.5 / 4.5 / 5.0` | **`4.34`** |
| **#13** | **B5-1: `Brem-Molière-KalmanNet`** | Beyond-5 (Engine I 可选) | `5.0 / 5.0 / 4.5 / 3.5 / 4.0 / 5.0 / 4.0 / 3.5 / 4.5` | **`4.32`** |
| **#14** | **P3: `VarSurprise-Distill`** | Dir B (扩展 A) | `4.5 / 4.5 / 4.5 / 4.0 / 4.0 / 4.5 / 4.0 / 4.0 / 4.5` | **`4.27`** |
| **#15** | **B5-2: `Transport-Hydra & Broken-Cl(1,3)-GATr`** | Beyond-5 (扩展 B) | `5.0 / 4.5 / 4.5 / 4.0 / 3.0 / 4.0 / 4.5 / 3.5 / 5.0` | **`4.20`** |
| **#16** | **P5: `TauShell-FMPE`** | Beyond-5 (扩展 B) | `4.5 / 4.5 / 4.0 / 3.5 / 3.0 / 4.0 / 3.5 / 4.5 / 4.5` | **`3.96`** |

- **更新后四阶算力预算（`[假设 / Hypothesis]`，基于 `4×` 加速估算，精确求和）**：
  - **`Stage G6-0`**: **`~16 GPU-h`**（`R3` `mmap_dir` 重建 + `Gen6-P0` 4 独立种子 + `StressGen6-Realistic` + `G7` 基线画像）
  - **`Stage G6-1`**: **`~159 GPU-h`**（**Priority #1 `Engine 0` 4 Pilots = `~60 GPU-h`** [`Pilot-0A 8h`, `0B 16h`, `0C 16h`, `0D 20h`] + 并行 `Engines I–III` 8 Pilots = **`~99 GPU-h`**）
  - **`Stage G6-2`**: **`~146 GPU-h`**（`Engine 0 + Engines I–III` 组合 `28 h` + Pass-1 OOF 三方 `16 h` + `3×4` IsoFLOP `60 h` + 旗舰 `M=4` 独立种子 `42 h`）
  - **`Stage G6-3`**: **`~19 GPU-h`**（全像素 `48a9e3d` 压力测试 + `v6_clean_v3` + `2k Wilks/1k Hermans` + `Gen6-Holdout-Int r==12\Tune2k` 单次盲测）
  - **总计**：`16 + (60 + 99) + 146 + 19 =` **`~340 GPU-h`**（并行工期 `~15–18` 天；如 `Engine 0` 取代 `Pilot-4a` 质心前端可省 `~8–10 h` $\to$ `~330 h`）。
- **Gen6 实机训练精度、吞吐与封存集指标**：**`未测量`**（本阶段零训练、零解封）。

### 5. 强制性训练前独立子代理逐行代码与物理审计门禁（Hard Gate `G6-Audit / G1–G7`）

- **制度红线**：任何新增或修改的 C++/Python 模块在提交 HTCondor / Kubeflow 作业前，**严禁仅凭单元测试通过即放行**，必须交由**全新启动、零作者上下文（fresh subagent）**的独立审计代理执行 **Line 1 至 EOF 逐行审阅**，逐字核对官方 `Pinpoint_G4` 源码、官方样本管线及仓库兄弟模块，并归档带 Git/配置 SHA-256 的 `pre_train_audit_signoff.json`：
  - **`G1`**：精确节距 `0.020800 × 0.022800 mm`（边缘残差 `== 0.00 μm`）、Provenance 防二次饱和与二次扩散、SCT `17/580 μm` 涂抹与非零 3D `NOMAD`；
  - **`G2`**：全链路 `0.00%` 隐蔽截断（清除 `max_pix=2048`/`4096`/`384`/`64`/`256+256`/`20`），注入 `16,489` 暗像素后真 $\tau$/charm 留存 `> 99.5%`；
  - **`G3`**：废除 `>100 μm` 栅格化、1D 混池、`p=8 GeV` 宽窗、`150 μm` 地板与 `10 μm` 薄硅单层角度伪回归；合成 `100 GeV` 径迹 IP 误差 `< 12.0 μm`；
  - **`G4`**：`Gate-A == 0.0`、掩码篡改差 `== 0.0`、`LUPI` 学生硅篡改差 `== 0.0`；
  - **`G5`**：`seal_violations == 0`、`oof_overlap == 0`、`B=1 vs B=128` `i.i.d. <= 1e-5`（0 `BatchNorm`）；
  - **`G6`**：全部 `is_bf16_supported(including_emulation=False)`、几何/INFERNO 锁 `IEEE-FP64`、Sinkhorn/`Cl(1,3)` 锁 `FP32`、训练步主机同步 `== 0`、`Overfit-64` 健康且 Stage-2 主头漂移 `== 0.0000`；
  - **`G7`**：实测 `FlopCounterMode` GFLOPs、峰值 VRAM（`< 10 GB` 适配 `MIG 1g.12gb`）、吞吐（`>= 800 evt/s`）与 `StressGen6-Realistic` 冒烟签署。

### 6. 本阶段新增/更新仓库产物路径清单 `[事实 / Observed fact]`

- **新增专题文档**：[roadmap/gen6/08_full_pixel_resolution_study.md](../roadmap/gen6/08_full_pixel_resolution_study.md)
- **新增英文技术图**：[roadmap/gen6/figures/fig5_full_pixel_resolution_pipeline.png](../roadmap/gen6/figures/fig5_full_pixel_resolution_pipeline.png)（绘图脚本：[generate_gen6_figures.py](../roadmap/gen6/scripts/generate_gen6_figures.py)）
- **全面同步更新的 8 份蓝图文档**：[README.md](../roadmap/gen6/README.md)、[01](../roadmap/gen6/01_current_architecture_and_bottleneck_audit.md)、[02](../roadmap/gen6/02_comprehensive_literature_review.md)、[03](../roadmap/gen6/03_candidate_research_proposals.md)、[04](../roadmap/gen6/04_proposed_gen6_architecture.md)、[05](../roadmap/gen6/05_controlled_experimental_roadmap.md)、[06](../roadmap/gen6/06_prioritisation_and_publication_strategy.md)、[07](../roadmap/gen6/07_implementation_ready_technical_design.md)
- **本阶段报告**：[workbook/2026-12-02_stage339_full_pixel_resolution_and_audit_governance.md](./2026-12-02_stage339_full_pixel_resolution_and_audit_governance.md)

---

## 阶段性结论

### 已有数据与源码证据支持的事实结论 `[事实 / Observed fact]`

1. **PINPOINT 高能 $\tau$ 衰变处于像素节距主导物理体制，而 `E5-0B` 丢掉了绝大部分原生微米信息**：`>75%` 的 `Front30` $\tau$ 带电子体单模组 MCS `< 20.8 μm`（中位 `61.3 GeV` $\to$ `7.3 μm`），2 平面理论 IP 仅 `8.7 / 5.8 μm`，官方 ROOT `Hits/pixelHits` 已 100% 无损保存，但 `E5-0B` 经由 `max_pix=2048`（丢 `20.6%–76.3%`）、`ACORN 384`（丢 `74.7%`）、`150 μm` Billoir 地板（致盲 `86.7%` 1-prong）、`2,000 μm` FISTA 与 `9,748 μm` Stream-B 混池将分辨力劣化了 `16×–470×`。
2. **`10 μm` 无磁场薄硅的真实信息边界已彻底厘清**：单平面几何扫掠仅 `0.18 μm`（P90 `0.74 μm`），不支持 CMS 式单层倾角/$p_T$ 回归；2D 像素戳的真实杠杆在于 `48a9e3d` `3.0 μm` 扩散亚像素质心（`6.00 → 3.86 μm`）、`<55 μm` 3-prong 合并拆簇（`54.1%–84.4%` 合并率）、同像素 `2× MIP dE/dx` 重叠标记及 `16,489` 暗像素分离。
3. **无损全像素在 EOS 存储与 GPU 显存上完全可行**：推荐旗舰 `R3` 方案在全量 `2.55M` 上仅需 `21.96–30.12 GB`（全 `r<=14` 合计 `~51–63 GB`），`B=128` 活性硅显存仅 `~1.45–2.0 GB`、`~5.80 GFLOPs/活性例`，可在 `MIG 1g.12gb` 与 `T4 16GB` 上以纯 PyTorch $O(N)$ 流畅运行。
4. **全套文档、文献、排序、图表与 `G6-Audit` 治理体系已无缝闭合**：83 组核验文献、16 项精确重排提案（`P0-PixB/A/C/D` 占据前 4）、`~340 GPU-h` 预算、5 幅英文图及零豁免 `G1–G7` 独立子代理训练前逐行审计红线全部一致落地，`seal_violations = 0`。

### 待实验检验的核心研究假设 `[假设 / Hypothesis]`

1. **`Engine 0` 攻克 `Front30` `24.4 pp` 鸿沟假设**：部署 `R3` 无损全像素 + `SmartPixStampNet 7×7 MDN` + `PA-FlatFormer (4D-nD-RoPE)` + `Ray-Sheared Foveal-DeepCore` + `Triplet-Kink GNN` + 无地板 `FP64 NDIVE-Billoir-v2`，预期在 `Stage G6-1` 即可显著压缩 `Front30 PV XY`（目标 `< 90 μm`，最终组合 `35–65 μm`）、解析 `>75%–85%` 的 `25–50 μm` 3-prong 合并簇并将 `Front30 T@1%` 推向 `40%–48%`（当前 **`未测量`**）。
2. **`48a9e3d` 高暗噪与全探测器增益传导假设**：`Pinpoint-EDmamba (86.4K) + Cross-Plane SRD + DiffSensor-FullPix` 预期在 `16,489` 乃至 `3×` 暗像素 + `10` 热像素列下保持 `> 99.5%` 信号留存与 `< 2.0 pp` 跨域衰减；经 `Split-MCS-HGPF-UOT`、**`0.091–0.155 mrad`**（$Y$ 偏转面 `0.100 / 0.155 mrad`）`IPT-Spec` 缝合与 `LUPI` 将 `Engine 0` 增益传导至 `InBore` 与 `ScintOnly`，配合 `Engines I–III` 组合冲刺旗舰 `Full T@1% ~ 27%–31%` 与 `Z0_sys,2t ~ 1.45–1.75σ`（均属待证伪假设，当前 **`未测量`**）。

---

## 下一步计划

严格遵循 **先过 `G6-Audit`，后动 GPU 算力** 原则，按 [05_controlled_experimental_roadmap.md](../roadmap/gen6/05_controlled_experimental_roadmap.md) 与 [07_implementation_ready_technical_design.md](../roadmap/gen6/07_implementation_ready_technical_design.md) 启动 **Stage G6-0 + Priority #1 `Engine 0` 实施闭环**：

1. **编码实现与 6 套自动化测试闭环（零正式训练）**：
   - **具体任务**：按 [07_implementation_ready_technical_design.md](../roadmap/gen6/07_implementation_ready_technical_design.md) 实现精确 `20.8000 × 22.8000 μm` 节距补丁、`R3` 无损双表 `fast_rdf_extractor.hpp` / `build_csr_cache_rdf.py --format mmap_dir`、`src/analysis/flavour/gen6/` 清洁底座（含 `Gen6SealAuditGuard`、`DiffSensor` Provenance 守卫、无地板 `FP64 NDIVE-Billoir-v2`、`Engine 0` 与 `Engine II` 核心模块）及 6 套测试套件（含 `tests/test_gen6_full_pixel_resolution.py`）。
   - **验收标准**：6 套测试套件 **100% PASS**（`0.00 μm` 边缘误差、`0.00%` 截断、`100 GeV` IP `< 12.0 μm`、`>99.5%` 暗噪信号留存、`Gate-A == 0.0`、`Overfit-64 < 0.05`）。
2. **触发强制性全新独立子代理训练前逐行审计（Hard Gate `G6-Audit / G1–G7`）**：
   - **具体任务**：在提交任何 HTCondor / Kubeflow 作业前，启动**全新零作者上下文子代理**对全部新增/修改源码执行 Line 1 至 EOF 逐行审阅，逐字对照官方 `Pinpoint_G4` 源码与兄弟模块，实测 `FlopCounterMode` / VRAM / 吞吐并签发 `pre_train_audit_signoff.json`。
   - **验收标准**：`G1–G7` **7/7 零缺陷签署通过**（未签署严禁放行作业）。
3. **启动 Stage G6-0 (`~16 GPU-h`) 与 Priority #1 `Pilot-0A..0D` (`~60 GPU-h`) 并行 `Pilot-1..8` (`~99 GPU-h`)**：
   - **具体任务**：重建 `r <= 14` 无损 `R3` `mmap_dir`（`r == 12 \setminus \text{Tune2k}` 立即 `chmod -R 444` 封存）；完成 `Gen6-P0` 4 独立种子清洁基线与 `StressGen6-Realistic` 标定；随后优先投产 `Pilot-0A (R3 Base + Zero-Floor)`、`Pilot-0B (P0-PixA)`、`Pilot-0C (P0-PixB)`、`Pilot-0D (P0-PixC+D)`，并与 `Engines I–III` 8 项 Pilot 并行消融。
   - **验收标准**：通过 `Gate G6-0`（吞吐 `>= 3.5× E5-0B`、`100 GeV` IP `< 12.0 μm`）及各项 `Gate G6-1`（配对 McNemar/DeLong $p < 0.01$、零 `cond_BA3/Pull/ECE` 退化、`Front30 PV XY < 90 μm`），仅优胜项进入 `Stage G6-2` 组合与 `3×4` IsoFLOP 缩放。
