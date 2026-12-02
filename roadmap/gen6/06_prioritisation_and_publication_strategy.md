# Pinpoint-Gen6 研究优先级量化评估、组合规划与顶级发表战略

- **文档定位**：Pinpoint-Gen6 总体技术路线文档 **Deliverable 6**（**全部 16 项候选提案**——含 Priority-#1 全像素分辨率专项 `P0-PixA/B/C/D` + 原 12 项提案——九维量化排序、四大核心引擎收敛决策、三周期研究组合规划与顶级发表战略）。
- **关联文档**：
  - 现状与瓶颈审计：[01_current_architecture_and_bottleneck_audit.md](./01_current_architecture_and_bottleneck_audit.md)
  - 领域文献综述：[02_comprehensive_literature_review.md](./02_comprehensive_literature_review.md)
  - 16 项候选研究提案：[03_candidate_research_proposals.md](./03_candidate_research_proposals.md)
  - 统一 Gen6 架构设计：[04_proposed_gen6_architecture.md](./04_proposed_gen6_architecture.md)
  - 受控实验路线图与审计治理宪章：[05_controlled_experimental_roadmap.md](./05_controlled_experimental_roadmap.md)
  - 可直接实施工程规范：[07_implementation_ready_technical_design.md](./07_implementation_ready_technical_design.md)
  - 全像素分辨率专题深度研究：[08_full_pixel_resolution_study.md](./08_full_pixel_resolution_study.md)
- **基线日期与认识论契约**：2026-12-02；所有历史基线与 `Pinpoint_G4` 实测数据标注 **`[Fact]`**，所有面向 Gen6 的性能预期与发表规划标注 **`[Hypothesis]`**；全部 16 项提案加权分值经 Python 复核精确至小数点后 4 位（误差 `0.0000`）。

---

## 1. 全部 16 项候选提案九维量化评分与总排序矩阵

### 1.1 透明量化评分准则（1–5 分制，权重与前版严格一致，零分数膨胀）

对 [03_candidate_research_proposals.md](./03_candidate_research_proposals.md) 的全部 16 项候选提案（新增 Priority-#1 全像素四项提案 `P0-PixA/B/C/D` 与既有 12 项提案采用同一把客观标尺，既有 12 项分值一字未改）按 9 个独立维度逐项评分（`1.0` = 弱/低，`3.0` = 中等/稳健，`5.0` = 极高/突破性），总分 $S = \sum_{k=1}^{9} w_k D_k$（$\sum w_k = 1.00$）：

| 维度 | 权重 $w_k$ | 客观评估标准 |
| :--- | :---: | :--- |
| **D1 Scientific Novelty** | `12%` | 相对 2022–2026 已发表 ML/HEP 文献（见 [02_comprehensive_literature_review.md](./02_comprehensive_literature_review.md)）的真实方法论原创度 |
| **D2 Physical Relevance** | `14%` | 与 PINPOINT `20.8 × 22.8 μm` (`10 μm` 薄硅) 像素节距受限物理、厚钨微顶点、带电/中性簇射、$W^{184}$ Charm 及 `Pinpoint_G4@48a9e3d` 探测器响应的紧耦合程度 |
| **D3 Expected Information Gain** | `10%` | 无论成败，受控实验能提供的明确科学证伪信息量 |
| **D4 Potential Performance Improvement** | `18%` | 对 `Full/Front30/InBore T@1% & 0.1% FPR`、`Front30 PV XY`、`W184 Charm` 与 $Z_{0,\text{sys}}^{2\text{t}}$ 的预期净杠杆 |
| **D5 Implementation Feasibility** | `12%` | 代码复杂度、PyTorch/CUDA 依赖成熟度（优先零 `spconv`/`MinkowskiEngine` 风险）、与既有管道兼容度及 1–2 周可落地性 |
| **D6 Computational Cost Efficiency** | `10%` | 算力 ROI（`5.0` = 净省算力、极低 FLOPs/VRAM 或 `< 1 GPU-h`/seed；`1.0` = 高昂算力开销） |
| **D7 Robustness** | `8%` | 对 `48a9e3d`（`3.0 μm` 扩散、`16,489` 暗像素、热像素列、非对称 Birks、Rényi 时间、`17/580 μm` SCT 涂抹）与跨种子波动的抗性贡献 |
| **D8 Statistical Validity** | `8%` | 对 `9/9 PV Pulls`、`RN-LA`/OOF 无偏性、主任务零漂移与未修正 `raw Gate 1–5` 闭合的贡献 |
| **D9 Publication Potential** | `8%` | 冲击 PRL/Nature Physics/PRX、NeurIPS/ICML/ICLR 或 Nature MI/MLST 的独立成文潜力 |

### 1.2 全部 16 项候选提案量化评估与总排名表（Python 精确至 `0.0001` 复核）

| 综合排名 | 提案编号与代号 | 方向 / 所属引擎 | D1 新颖 | D2 物理 | D3 信息 | D4 收益 | D5 可行 | D6 省算 | D7 鲁棒 | D8 统计 | D9 发表 | **加权总分 (/5.00)** | 归并协同角色与核心评语 |
| :---: | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :--- |
| **#1** | **`P0-PixB`: `SubPixel-MicroVertex-KinkGraph`** | **Dir P0 (Engine 0)** | `5.0` | `5.0` | `5.0` | `5.0` | `4.5` | `5.0` | `4.5` | `5.0` | `5.0` | **`4.90`** | **Priority #1 最高杠杆物理破局**：废除 `150 μm` 地板与 `8 GeV` 宽窗，以仅 `~0.62 GFLOPs` 释放 `86.7%` 1p-$\tau$（`3–10σ`）、材料先验 Kink 与 `0.091–0.155 mrad`（Y 弯折面 `0.100/0.155 mrad`）`IPT-Spec` 缝合（同时惠及 `Front30` + `Interm150` + `20.8%` `InBore`！） |
| **#2 (并列)** | **`P0-PixA`: `Pinpoint-FoveaPix-SplitNet`** | **Dir P0 (Engine 0)** | `5.0` | `5.0` | `5.0` | `5.0` | `4.5` | `4.5` | `4.5` | `4.5` | `5.0` | **`4.81`** | **Priority #1 无损像素底座与拆簇前端**：100% 纯 PyTorch 根除 `20.6%–74.7%` 截断与 `9.75 mm` 混池，`7×7` 物理诚实 MDN 拆解 `<55 μm` 3-prong 合并簇 + `6×64×64` 射线剪切中央凹原生像素变焦 |
| **#2 (并列)** | **`P0-PixC`: `PixMorph-EDmamba & Cross-Plane SRD-PixelJEPA`** | **Dir P0 (Engine 0)** | `5.0` | `5.0` | `5.0` | `4.5` | `4.5` | `5.0` | `5.0` | `4.5` | `5.0` | **`4.81`** | **Priority #1 去暗噪守门员与微米预训练**：`86.4K` 物质调制双向 SSM + 数学证明的零真值跨层 `SRD`（保 `3.6 μm` 扩散边缘且免疫热像素列）+ 原生 `2.0 μm` 预训练彻底终结 S328 `675 μm` 死角 |
| **#4** | **`P0-PixD`: `DiffSensor-FullPix & Micro-to-Macro UOT-LUPI`** | **Dir P0 (Engine 0)** | `4.5` | `5.0` | `5.0` | `4.5` | `4.5` | `5.0` | `5.0` | `4.5` | `5.0` | **`4.75`** | **Priority #1 `48a9e3d` 传感器共训与全探测器桥接**：逐行复刻 `PixelSD.cc` `erf` 扩散与同像素 `2× MIP` 叠加防 `30–60%` 域迁移崩溃；将微米分辨经 `Split-MCS-UOT` 与 `LUPI` 传导至 `75.7%` `ScintOnly` |
| **#5** | **P2: `MCS-UOT & PID-CoMM`** | Dir B (Engine I) | `5.0` | `5.0` | `5.0` | `5.0` | `4.5` | `4.5` | `4.0` | `4.0` | `5.0` | **`4.73`** | **Engine I 跨模态核心突破**：粒子级 Highland-MCS 锥半松弛 Dustbin Sinkhorn 对齐直接击碎 `3×256d` 全局池化与全局 `InfoNCE` 最大瓶颈，与 `P0-PixD` 天然融为一体 |
| **#6 (并列)** | **P4: `Carpe-RN-Scale`** | Dir E (Engine II) | `4.0` | `4.5` | `5.0` | `5.0` | `5.0` | `5.0` | `4.5` | `5.0` | `4.0` | **`4.69`** | **全盘必选工程先导底座（与 D-1 合一为 Engine II）**：`4×` 加速 + `9.5×` Kish $N_{\text{eff}}$ + 消除 `-12.1%` OOF 偏差，为 `Engine 0` 与全量 `2.55M` 缩放释放算力 |
| **#6 (并列)** | **D-2: `Spectral-Tail-HydraLoRA & Unbinned-INFERNO-v2`** | Dir D (Engine III) | `5.0` | `4.5` | `4.5` | `4.5` | `4.5` | `5.0` | `4.5` | `5.0` | `5.0` | **`4.69`** | **最高 ROI 尾部破冰引擎（与 P6 合一为 Engine III）**：`< 0.8 h`/seed、数学保证 `0.0000` 主任务漂移，修复 Stage-2 `+0.00 pp` 与 `r=15` `Gate 1/2` |
| **#8** | **C-2: `TopoDecay-MIParT`** | Dir C (Engine I) | `4.5` | `5.0` | `4.5` | `4.5` | `4.5` | `4.5` | `3.5` | `4.0` | `4.5` | **`4.45`** | **重味 Charm 专克引擎**：修复 `pix_parent_tid` + 超度量 `True-LCAG` + 无双计数 `CleanFastMTT-v2` + 抗淹没正交读出，直打 `W184` 与高 $y$ 区 |
| **#9** | **C-1: `Pinpoint-HGPF-MaskNDIVE`** | Dir C (Engine I) | `5.0` | `5.0` | `4.5` | `5.0` | `3.0` | `3.5` | `5.0` | `3.5` | `5.0` | **`4.44`** | **超图粒子流与微顶点框架**：其硅质心前端由 `Engine 0 (P0-PixA/B)` 全面升级取代，核心 `HGPflow` 行归一化粒子关联层并入 `Engine I` 协同发力 |
| **#10 (并列)** | **D-1: `OrthoPLE-FAMO-WSD`** | Dir D (Engine II) | `4.0` | `4.0` | `4.5` | `4.0` | `5.0` | `5.0` | `4.5` | `4.5` | `4.0` | **`4.35`** | **优化与稳定性先导（与 P4 合一为 Engine II）**：根除 10-pass/双反传与 `lcag` 58% 梯度误伤，直降独立种子 `Gate 4 CV < 3.5%` |
| **#10 (并列)** | **P6: `DiffDigit-INFERNO`** | Beyond-5 (Engine III) | `4.5` | `5.0` | `4.5` | `4.0` | `3.5` | `4.0` | `5.0` | `4.5` | `4.5` | **`4.35`** | **量能器 `48a9e3d` 物理迁移护城河**：非对称 $e/h$ Birks + Rényi 时间 + 预缓存物理形状切向 `JVP`，与 `P0-PixD` CMOS 数字化互补覆盖全探测器 |
| **#12** | **P1: `Pinpoint-SuperJEPA`** | Dir A | `4.5` | `4.5` | `5.0` | `4.0` | `4.0` | `3.5` | `4.5` | `4.5` | `5.0` | **`4.34`** | **全探测器混合无教师预训练**：激活全量 `252k Pure-SSL` 与量能器 `Tobit` 饱和填补，与 `P0-PixC` 微米级硅预训练形成宏-微双层互补 |
| **#13** | **B5-1: `Brem-Molière-KalmanNet`** | Beyond-5 | `5.0` | `5.0` | `4.5` | `3.5` | `4.0` | `5.0` | `4.0` | `3.5` | `4.5` | **`4.32`** | **极低算力厚钨韧致辐射外科手术模块**：`< 2 ms`/批专治 `2.85 X_0`/步电子韧致辐射伪装 1-prong $\tau$ Kink，与 `P0-PixB` 天然互补 |
| **#14** | **P3: `VarSurprise-Distill`** | Dir B | `4.5` | `4.5` | `4.5` | `4.0` | `4.0` | `4.5` | `4.0` | `4.0` | `4.5` | **`4.27`** | **大质量 `ScintOnly` 专属杠杆**：异方差跨模态 `8D` Physical Surprise + 零推理增量 `LUPI`（可与 `P0-PixD` 全像素微拓扑教师融合放大收益） |
| **#15** | **B5-2: `Transport-Hydra & Broken-Cl(1,3)-GATr`** | Beyond-5 | `5.0` | `4.5` | `4.5` | `4.0` | `3.0` | `4.0` | `4.5` | `3.5` | `5.0` | **`4.20`** | **跨学科理论巅峰**：$(\Delta X/X_0, \Delta L/\lambda_I)$ 格林输运 SSM（免疫 `f_late`）+ Plücker 空间双向量几何代数；需严格 `FP32` 数值防护 |
| **#16** | **P5: `TauShell-FMPE`** | Beyond-5 | `4.5` | `4.5` | `4.0` | `3.5` | `3.0` | `4.0` | `3.5` | `4.5` | `4.5` | **`3.96`** | **逆运动学后验与生成护栏**：解决 `FastMTT` 与 `raw Gate 2` 极有价值，但在解析修复 `CleanFastMTT-v2` 之后作为专项 $E_\nu$ 展开与后验分支推进 |

### 1.3 去重与系统收敛决策（16 项提案 $\to$ `Engine 0` + 三大核心引擎 + 2 组可选正交扩展）

经 [04_proposed_gen6_architecture.md](./04_proposed_gen6_architecture.md) 与 [08_full_pixel_resolution_study.md](./08_full_pixel_resolution_study.md) 消重整合后，16 项提案无冗余收敛为单一统一架构 **`PinpointGen6UnifiedNet`**（全部编号与 `README` / `03` / `04` / `07` 严格一致；其中 `fig1` 展示 `Engines I–III` 宏观框架，`fig5` 专展 Priority #1 `Engine 0` 全像素管线）：

1. **核心引擎 0（Priority #1）— 原生 `20.8 × 22.8 μm` 全像素前端与全 15 层微顶点/折角引擎（`P0-PixA + P0-PixB + P0-PixC + P0-PixD`）**：无损 `R3` `mmap_dir` + 精确节距锁 $\to$ `Pinpoint-EDmamba (86.4K)` + `Cross-Plane SRD` $\to$ `SmartPixStampNet 7×7 MDN`（零单层角度幻觉）$\to$ `PA-FlatFormer (4D-nD-RoPE)` + `Ray-Sheared Foveal-DeepCore (4×6×64×64)` $\to$ `ETX4VELO` 共享击中 `Triplet-Kink GNN` + 无地板 `FP64 NDIVE-Billoir-v2` + $X_0(z)$ 材料感知 Kink + `0.091–0.155 mrad`（Y 弯折面 `0.100/0.155 mrad`）`IPT-Spec` 缝合 + `DiffSensor-FullPix` 可微 CMOS 共训；
2. **核心引擎 I — 粒子级跨模态关联与微顶点衰变层级（`P2 + C-1 + C-2 + B5-1` $\to$ `Split-MCS-HGPF-UOT` + `TopoDecayReasoner` + 可选 `Brem-KalmanNet`）**：承接 `Engine 0` 产出的亚像素拆分径迹与 `2× MIP` 转换标记，以半松弛 Dustbin Sinkhorn 能量守恒关联层彻底取代 `3×256d` 全局池化；
3. **核心引擎 II — 高吞吐无偏优化与缩放底座（`P4 + D-1` $\to$ `Gen6TrainEngine` + `ObservableFiLM-TaskPLE` / `OrthoPLE-FAMO-WSD`）**：在工程实施顺序上于 `Stage G6-0 / G6-1` 与 `Engine 0` 同步先行落地，提供 `3.5×–5×` 加速、`K=5` OOF 无偏与真独立低方差基线；
4. **核心引擎 III — 主任务零漂移尾部适配与可微物理响应闭合（`D-2 + P6` $\to$ `Gen6TailProfileStage2` + `DifferentiablePinpointDigitizer`）**：冻结 Stage-1 主权重 $W_0$（数学保证 `0.0000` 主任务漂移），以 `Spectral-Tail-HydraLoRA` + 预缓存物理形状切向 `Unbinned-Profile-INFERNO-v2` 打破 Stage-2 `+0.00 pp` 僵局并闭合 `raw Gate 1/2`；
5. **正交扩展 A（`P1 + P3`）**：全探测器 `Phase-0C SuperJEPA (Pure-SSL r==14)` 与 `M3-VarJEPA Surprise + LUPI`（与 `P0-PixC/D` 像素级预训练/蒸馏形成宏-微双层互补）；
6. **正交扩展 B（`B5-2 + P5`）**：基础物理算子（`Transport-Hydra` + `Broken-Cl(1,3)-GATr`）与质量壳流匹配反演（`TauShell-FMPE`），作为长线独立论文支线推进。

---

## 2. 三周期研究组合规划（Short / Mid / Long-Term Portfolio）

| 周期定位 | 实施窗口 | 纳入任务与提案组合 | 核心交付物与量化目标（预期值均为 `[Hypothesis]`） | 失败回退安全网 |
| :--- | :---: | :--- | :--- | :--- |
| **Short-Term**<br/>审计建制 + 全像素底座 + 最高 ROI 速赢 | **第 1–2 周** | • **落地强制 `G6-Audit (G1–G7)`** 与 6 套测试（含 `test_gen6_full_pixel_resolution.py`）<br/>• `Stage G6-0`（无损 `R3` `mmap_dir` + 精确 `20.8000×22.8000 μm` + 6 项修补 + `4×` Engine II `P4+D-1`）<br/>• **Priority #1 `Pilot-0A/0B/0C`**（去截断 + 去 `150 μm` 地板 + `FoveaPix-SplitNet` + `MicroVertex-KinkGraph`）<br/>• 并行 `Pilot-2`（`D-2` 零漂移 `Tail-HydraLoRA + Unbinned-INFERNO-v2`） | 达成 `0.00%` 截断、`100 GeV` 单迹 IP **`< 12 μm`**、训练提速 **`3.5×–5×`**；一周内打通 Stage-2 `+0.00 pp` 死局并闭合 **`raw Gate 1/2`**；首轮实证 `Front30` 微米级跃升与 `0.0000` 主任务漂移 | `Pilot-0A` 独立剥离修 Bug 净收益；`D-2` 为零初始化残差最差平滑退回 `Head-A`；所有作业均经 `G6-Audit` 前置防错 |
| **Mid-Term**<br/>全像素闭环、跨模态缩放与 `r==12` 盲测 | **第 3–7 周** | • **Priority #1 `Pilot-0D`**（`EDmamba 86.4K + Cross-Plane SRD + 2.0 μm PixelJEPA + DiffSensor`）<br/>• 并行完成 `Pilot-3..8`（`P2 MCS-UOT`、`C-2 TopoDecay`、`P1 SuperJEPA`、`P3 LUPI`）<br/>• `Stage G6-2`（`Engine 0 + Engines I–III` 累加组合 + $K=5$ OOF 三方对照 + `11.0M/21.5M/35.5M` Full-Pix [`8.0M/18.5M/32.0M` Centroid] $3\times 4$ IsoFLOP + $M=4$ 独立种子）<br/>• `Stage G6-3`（全像素 `48a9e3d` `StressGen6` + **`r == 12` 一次性盲测**） | 将 **`Front30 T@1%`** 从 `30.35%` 推向 **`40–48%`**（大幅逼近 `E2-I 54.77%` 天花板！）、**`Front30 PV XY`** 从 `157 μm` 压至 **`35–65 μm`**、**`Full T@1%`** 推向 **`27–31%`**、$Z_{0,\text{sys}}^{2\text{t}}$ 推向 **`1.45–1.75σ`**，并在 `r == 12` 完成 5/5 ATLAS 原始门闭环 | 全部按 [05_controlled_experimental_roadmap.md](./05_controlled_experimental_roadmap.md) Stage G6-1 硬门禁择优合入，任一分支未达 `p < 0.01` 或拖垮吞吐即刻 `Kill` |
| **Long-Term**<br/>基础物理算子与跨代范式探索 | **第 2–4 月** | • `B5-1`（`Brem-Molière-KalmanNet` 厚钨非高斯跳跃扩散滤波）<br/>• `B5-2`（`Transport-Hydra` $X_0/\lambda_I$ 纵深算子 + `Broken-Cl(1,3)-GATr`）<br/>• `P5`（`TauShell-FMPE` 质量壳流匹配后验与逐事例 $E_\nu$ 展开）<br/>• 迁移至合作组新版官方百万级 `Pinpoint_G4@48a9e3d+` MC 与未来 ALICE ITS3 MOSAIX 真实束流无真值 `Cross-Plane SRD` 在线自标定 | 冲击物理/ML 双栖顶级标杆论文；建立不依赖特定模拟版本的跨代通用固定靶中微子基础模型，并为合作组 `Cal-A / Cut-B` TDR 最终冻结做好技术储备 | 高度模块化，作为独立论文支线并行推进，绝不阻塞 Mid-Term 旗舰冻结交付 |

---

## 3. 顶级发表战略（旗舰全像素突破 + ML 顶会 / HEP 顶刊 / 跨探测器通用方法论）

围绕同一套受控、经 `G6-Audit` 审计、可 100% 复现的 Gen6 代码与实验资产，设立 **1 篇总旗舰突破论文（Paper P0）+ 三条互补发表赛道**，避免单篇堆砌过多异构创新导致叙事失焦：

### 3.1 旗舰主攻论文（Priority #1 Flagship Manuscript）

| 规划论文 | 核心提案支撑 | 核心科学声明（Target Claim） | 审稿人级必配物理实证与盲测标准 | 与先驱文献的精确差异化 |
| :--- | :---: | :--- | :--- | :--- |
| **Paper P0** (*PRL / Nature Physics*，或方法版 *NeurIPS Spotlight*)<br/>*Exploiting Native `20.8 μm` CMOS Pixel Resolution in Dense Tungsten-Silicon Neutrino Micro-Vertexing* | **`P0-PixA + P0-PixB + P0-PixC + P0-PixD` (`Engine 0`)** | 首次推翻“重钨靶多散射会淹没 `20 μm` 硅像素精度”的传统定性假设：在 TeV 对撞机中微子能谱下（`>75%` $\tau$ 子体 $E > 21.5\,\text{GeV}$），1-模组 Highland MCS（`7.3 μm` @ `61.3 GeV`）低于单像素节距，使原生 `20.8×22.8 μm` CMOS 追踪器处于**像素节距受限的亚 `10 μm` 黄金体制**；通过无损 `R3` + 物理诚实（零单层测角幻觉）`7×7` MDN 拆簇 + 射线剪切 `6×64×64` 中央凹变焦 + 无地板能量自适应共享击中 `Triplet-Kink` 图（含周期 $X_0(z)$ 材料密度似然）+ 零真值 `Cross-Plane SRD` 去暗噪与 `DiffSensor` 共训，实现亚 `10 μm` 撞击参数、`15–55 μm` 合并 3-prong 拆分、热像素/暗噪免疫以及跨越 `Front30 / Interm150 / IPT-Spec` 全 15 层的 $\nu_\tau$ 微顶点发现跃迁 | ① 精确 6 阶 `C0..C5` 与 `B0..B4` 消融表（严格隔离“去截断/去地板”与“新架构拆簇/中央凹/三元组”各自净增益）；② 实测 `100 GeV` 合成 IP `< 12 μm`（`48a9e3d` `< 7.5 μm`）、`d_0 < 150 μm` 1-prong 与 `<50 μm` 3-prong 子集跃升；③ `dbbdb51 ↔ 48a9e3d`（`16,489/49,467` 暗噪 + `3 μm` 扩散 + `10` 热列）零崩塌矩阵；④ 洁净未触碰 **`Gen6-Holdout-Int (r == 12, 250k)`** 单次盲测闭合 | 区别于 `CMS Smart Pixels`（依赖 `100 μm` 厚硅 + `3.8 T` 单层入射角回归，不适用 `10 μm` 无场硅）、`ATLAS MDN / CMS DeepCore`（缺全局无截断 `O(N)` 连续 `4D-nD-RoPE` 与共享击中四态折角图）、`LHCb ETX4VELO`（无 MDN 亚像素多假说与周期靶材 $X_0(z)$ 折角似然）及 `SRDTrans`（单帧 2D 盲点在 `95.6%` 1-px 体制下数学失效，首创跨层盲平面 `SRD` 定理） |

### 3.2 赛道 A：顶级机器学习会议（NeurIPS / ICML / ICLR）

| 规划论文 | 核心提案支撑 | 核心科学声明（Target Claim） | 审稿人级必配消融与通用验证 | 与先驱文献的精确差异化 |
| :--- | :---: | :--- | :--- | :--- |
| **Paper M1** (*NeurIPS / ICML*)<br/>*Zero-Drift Low-Rank Tail Representation Adaptation for Extreme Rare-Event Discovery under Nuisance Uncertainty* | **`D-2 + P6 + P5`** | 在极低误报率（$\text{FPR} \le 10^{-3}$）与讨厌参数共存场景下，谱范数受限非对称低秩旁路（`Tail-HydraLoRA`）配合 HT 无偏 `SOPA-pAUC`、鞅二阶矩护栏与无分箱连续轮廓 Fisher（`Unbinned-INFERNO-v2`），可在**数学保证主任务零退化**的前提下打破冻结读出饱和并闭合密度比校准 | ① PINPOINT `2.55M` 上对比冻结头 / 全解冻 / 普通 LoRA / 谱受限 HydraLoRA；② 展示主任务 `0.0000` 漂移与 `raw Gate 1/2` 收敛；③ 补 1 个公开非 HEP 极端稀有检测基准（如金融欺诈/天文瞬变或 LHC Olympics 公开集）验证跨领域通用性 | 区别于 `HydraLoRA`（无谱界/无极低 FPR/无主任务零漂移保证）、`SOPA`（无重要性采样/鞅矩护栏）与 `INFERNO`（离散软直方图易空箱、无预缓存物理形状 `JVP`、非低秩旁路） |
| **Paper M2** (*ICLR / NeurIPS*)<br/>*Physics-Biased Unbalanced Optimal Transport and PID-Complete Teacher-Free Predictive Learning for Partially-Observed Multi-Modal Sensors* | **`P2 + P1 + P3 + P0-PixD`** | 在传感器覆盖严重不对称且存在无源物理信号（中性粒子）与不可约随机性的多模态系统中，融合随机输运锥半松弛 Dustbin `MCS-UOT`、全信息分解无教师 `CoMM-SuperJEPA (SIGReg)`、截尾 `Tobit` 填补与异方差跨模态 `Surprise / LUPI`，同时突破低 FPR 尾区退化与覆盖缺失域迁移 | ① 信息论合成实验验证捕获 $R+U+S$（对比 `InfoNCE` 丢失 $U, S$）；② PINPOINT 等参 `B0..B4` 与 `A0..A4` 完整消融 + **等算力 `16 ep` Scratch 硬对照**；③ `test_mask_invariance == 0.0` 与 `Pure-SSL` 净增量曲线 | 区别于 `CoMM`/`FactorCL`（无半松弛 OT 粒子分解、无截尾饱和）、`SuperJEPA`/`LeJEPA`（单模态、未解 `0.1% FPR` 尾区与截尾观测）与 `UniDistill`（未结合 $\mathcal{H}_{\text{null}}$ 物理意外度与微米拆簇教师） |
| **Paper M3** (*NeurIPS / ICLR*, Long-Term)<br/>*Material-Budget Quasiseparable State-Space Operators and Plücker-Clifford Geometric Algebra for Heavy-Target Particle Cascades* | **`B5-2 + B5-1`** | 将非均匀分层物理输运格林函数嵌入双向拟可分矩阵混合器（`Transport-Hydra`），并耦合可控对称破缺的 $\mathrm{Cl}(1,3)$ 空间角动量双向量几何代数与非高斯跳跃-扩散神经卡尔曼滤波，实现线性复杂度、模拟时间伪影免疫与极端稀有拓扑高样本效率 | ① 对比无物质预算 `Hydra` vs $\Delta z$ vs $(\Delta X/X_0, \Delta L/\lambda_I)$；② 对比无破缺 `L-GATr` vs 可控破缺 `Plücker-GATr` 少样本效率曲线（`10%–100%`）；③ 4 模态厚钨非高斯滤波 `NAR` 跨能区 OOD（`10 GeV → 3 TeV`）泛化 | 区别于 `Hydra/Mamba-2`（纯均匀序列无物理输运衰减核）、`L-GATr`（无空间 Plücker 双向量与固定靶束流/偶极场破缺）及 `KalmanNet`（无 Bethe-Heitler 跳跃与切向辐射锥） |

### 3.3 赛道 B：顶级高能物理实验与唯象期刊（PRL / PRD / JHEP / EPJC）

| 规划论文 | 核心提案支撑 | 核心物理故事与目标声明 | 必配物理验证与盲测标准 |
| :--- | :---: | :--- | :--- |
| **Paper H1** (*PRL / EPJC / PRD*)<br/>*End-to-End Full-Pixel Particle-Flow Micro-Vertexing and Unbinned Discovery Sensitivity for HL-LHC Tau Neutrinos at FASER Upgrade / PINPOINT* | **`Gen6-P0 + Engine 0 + Engine I + Engine II + Engine III`** | 系统揭示并根治重钨-硅混合靶中微子探测器五大瓶颈（原生 `20.8 μm` 像素截断与 `150 μm` 地板、全局池化、`pix_parent_tid` 谱系断链、厚钨电子韧致辐射与 $W^{184}$ Charm 混淆、`16,489` 暗噪与 `dbbdb51` 伪影），以单一统一全像素粒子流微顶点网络全面刷新 2 吨 HL-LHC 含全套率+形系统误差的 $\nu_\tau$ 发现灵敏度 $Z_{0,\text{sys}}^{2\text{t}}$ | 必须在洁净未触碰 **`Gen6-Holdout-Int (r == 12, 250k)`** 单次盲测闭合全部 5/5 ATLAS 原始门、诚实 `17/580 μm` SCT 与全像素 `StressGen6-Realistic`、双先验（`mc8588_exact` + `stage330_fiducial`）与分 $\tau$ 衰变道效率分解 |
| **Paper H2** (*PRD / JHEP*)<br/>*Rare-Event Neural Scaling Laws, Unbiased Out-of-Fold Importance Sampling, and Mass-Shell Flow Inversion for Collider Neutrino Physics* | **`P4 + P5 + P1`** | 首次建立高能物理极端稀有信号（$S/B \sim 3\times 10^{-3}$）跨几何覆盖分区的异质神经缩放定律，实证并数学修复迭代硬负挖掘中的样本内偏差（`-12.1%`）与动态 `RN-LA` 契约，并展示质量壳流匹配（`TauShell-FMPE`）在不可见 $\nu_\tau$ 动量反演与逐事例 $E_\nu$ 展开中的精确后验覆盖 | 完整 $3\times 4$ IsoFLOP 双曲面拟合图、`In-Sample vs K=5 OOF vs 2.55M Full` 严格统计对比、5D 质量壳后验 `Hermans SBC` 覆盖率与逐事例 $E_\nu$ 展开偏差检验 |

### 3.4 赛道 C：跨探测器 / 跨实验通用方法论期刊（Nature Machine Intelligence / MLST / JINST / CPC）

提炼 Pinpoint-Gen6 五项独立于特定探测器几何的科学智能基础范式，构建跨大型科学装置的直接迁移矩阵（可作为跨实验方法旗舰论文投稿 *Nature Machine Intelligence* 或 *Machine Learning: Science and Technology (MLST)*）：

| Gen6 通用科学智能抽象 | 核心解决的共性实验物理难题 | 直接可迁移的国际大型实验装置与对应物理靶点 |
| :--- | :--- | :--- |
| **1. `FoveaPix-SplitNet` + `Cross-Plane SRD` + `DiffSensor` 超薄 CMOS 全像素闭环** | 下一代超薄超密像素追踪器面临亿级通道暗噪/热像素、近距准直多叉合并簇与模拟-实测电荷扩散域偏移 | • **ALICE ITS3 (MOSAIX)**：同款 `20.8×22.8 μm` 弯曲超薄硅重味 $D/\Lambda_c$ 微顶点重建<br/>• **LHCb VELO Upgrade II / Belle II / FASER$\nu$2**：准直多叉拆簇、飞行折角发现与无真值热像素在线自标定 |
| **2. `Split-MCS-UOT` 半松弛最优传输带电/中性分解 + `Front30 → ScintOnly` 特权蒸馏** | 高密采样/稀疏采样混合探测器中，带电径迹与中性簇射混叠及局部高精度子探测器覆盖不全 | • **FASER$\nu$2 & SND@LHC**：乳胶/硅微顶点段 $\to$ 下游钨-闪烁体/铁量能器迁移<br/>• **ATLAS / CMS HGCAL & Calo-Track PF**：内层硅径迹与高粒度量能器中性 $\pi^0/\gamma$ 解混<br/>• **DUNE Near Detector（ND-LAr + TMS）**：高分辨液氩区特权蒸馏至粗采样下游磁谱仪 |
| **3. `Brem-Molière-KalmanNet` 非高斯厚物质跳跃-扩散神经算法滤波** | 高 $Z$ 辐射介质中电子 Bethe-Heitler 灾难性辐射与 Molière 大角尾伪装成短寿命重味衰变折角 | • **LHCb VELO / Belle II**：射频箔/像素层内低能电子辐射与 $B/D/\tau$ 1-prong 折角分离<br/>• **SHiP / FASER$\nu$2 / 缪子对撞机**：高密铅/钨靶内电子与重轻子/长寿命暗粒子（LLP）单叉折角甄别 |
| **4. 零泄漏 `Tobit-SuperJEPA + 2.0 μm SRD-PixelJEPA` 截尾传感器预训练** | 真实探测器存在光电倍增管/SiPM 饱和截断、通道暗噪及海量无标签束流/宇宙线数据无法被纯 MC 监督预训练利用 | • **DUNE / ICARUS / SBND LArTPC**：在海量真实宇宙线与束流无标签数据上做无坐标捷径电离填补预训练<br/>• **IceCube / KM3NeT**：DOM 光电倍增管饱和截尾下的无标签高能中微子拓扑预训练 |
| **5. 主任务零漂移 `Spectral-Tail-HydraLoRA + Unbinned-Profile-INFERNO-v2`** | 通用多类基础模型既要服务常规校准/重建，又要在极低误报（`0.1% FPR`）与强探测器系统误差下最大化发现显著度 | • **ATLAS / CMS 稀有希格斯双产生 ($HH$) / 暗物质 / BSM 搜寻**：在不破坏全局对象标记器校准的前提下，针对单一高系统误差信号区做零漂移无分箱轮廓似然低秩微调 |

### 3.5 实验里程碑与论文成稿依赖矩阵

| 论文代号 | 依赖完成的实验门禁（见 [05_controlled_experimental_roadmap.md](./05_controlled_experimental_roadmap.md)） | 所需数据盲测级别 | 预计成稿窗口 |
| :--- | :--- | :--- | :---: |
| **Paper P0（旗舰）** | **`G6-Audit` + `Stage G6-0` + `Pilot-0A/0B/0C/0D` 全套 `Engine 0` 消融 + `Stage G6-3` 全像素 `48a9e3d` 闭合** | `Gen6-Val-Dev (r == 11)`（方法版可先行投递）+ **`Gen6-Holdout-Int (r == 12, 250k)`**（PRL / Nature Physics 终版） | 第 5–7 周 |
| **Paper M1** | `G6-Audit` + `Stage G6-0` + `Pilot-2 (D-2 + P6-Tail)` + 1 项公开非 HEP 基准验证 | `Gen6-Val-Dev (r == 11)` 即可支撑方法论投稿（无需提前消耗 `r == 12`） | 第 3–4 周 |
| **Paper M2** | `G6-Audit` + `Stage G6-0` + `Pilot-3 (P2)` + `Pilot-5 (P1 + Pure-SSL)` + `Pilot-6 (P3)` + 信息论合成验证 | `Gen6-Val-Dev (r == 11)` + `Pure-SSL (r == 14)` | 第 5–6 周 |
| **Paper H1** | `Stage G6-2` 旗舰（`Engine 0 + Engines I–III`）$M=4$ 独立种子 + `Stage G6-3` 全量闭合 | 必须完成 **`Gen6-Holdout-Int (r == 12, 250k)`** 一次性盲测（`Cal-A/Cut-B` 保持封存留待合作组 TDR） | 第 7–8 周 |
| **Paper H2** | `Stage G6-2` $3\times 4$ IsoFLOP 扫描 + Pass-1 OOF 三方对照 + `Pilot-7 (P5)` | `Gen6-Val-Dev (r == 11)` + `Gen6-Holdout-Int (r == 12)` 复用冻结旗舰输出 | 第 8–10 周 |
| **Paper M3 / Track C** | `Pilot-4b (B5-1)` + `Pilot-8 (B5-2)` + 跨模拟版本 `v6_clean_v3` / `48a9e3d+` 与跨装置公开基准迁移 | 非封存 `r <= 14` + 公开跨实验模拟基准 | 第 3–4 月 |
