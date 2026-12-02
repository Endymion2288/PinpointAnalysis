# Pinpoint-Gen6 研究优先级量化评估、组合规划与顶级发表战略

- **文档定位**：Pinpoint-Gen6 总体技术路线文档 **Deliverable 6**（12 项候选提案九维量化排序、模块收敛决策、三周期研究组合规划与三轨顶级发表战略）。
- **关联文档**：
  - 现状与瓶颈审计：[01_current_architecture_and_bottleneck_audit.md](./01_current_architecture_and_bottleneck_audit.md)
  - 领域文献综述：[02_comprehensive_literature_review.md](./02_comprehensive_literature_review.md)
  - 12 项候选研究提案：[03_candidate_research_proposals.md](./03_candidate_research_proposals.md)
  - 统一 Gen6 架构设计：[04_proposed_gen6_architecture.md](./04_proposed_gen6_architecture.md)
  - 受控实验路线图与治理宪章：[05_controlled_experimental_roadmap.md](./05_controlled_experimental_roadmap.md)
  - 可直接实施工程规范：[07_implementation_ready_technical_design.md](./07_implementation_ready_technical_design.md)
- **基线日期与认识论契约**：2026-12-02；所有历史基线数据标注 **`[Fact]`**，所有面向 Gen6 的性能目标与发表规划标注 **`[Hypothesis]`**；全部加权分值经精确算术复核。

---

## 1. 全部 12 项候选提案九维量化评分与总排序矩阵

### 1.1 透明量化评分准则（1–5 分制）

对 [03_candidate_research_proposals.md](./03_candidate_research_proposals.md) 的全部 12 项候选提案按 9 个独立维度逐项评分（`1.0` = 弱/低，`3.0` = 中等/稳健，`5.0` = 极高/突破性），总分 $S = \sum_{k=1}^{9} w_k D_k$（$\sum w_k = 1.00$）：

| 维度 | 权重 $w_k$ | 客观评估标准 |
| :--- | :---: | :--- |
| **D1 Scientific Novelty** | `12%` | 相对 2022–2026 已发表 ML/HEP 文献（见 [02_comprehensive_literature_review.md](./02_comprehensive_literature_review.md)）的真实方法论原创度 |
| **D2 Physical Relevance** | `14%` | 与 PINPOINT 厚钨微顶点、带电/中性簇射、$W^{184}$ Charm 及 `Pinpoint_G4@48a9e3d` 探测器物理的紧耦合程度 |
| **D3 Expected Information Gain** | `10%` | 无论成败，受控实验能提供的明确科学证伪信息量 |
| **D4 Potential Performance Improvement** | `18%` | 对 `Full/Front30 T@1% & 0.1% FPR`、`W184 Charm` 与 $Z_{0,\text{sys}}^{2\text{t}}$ 的预期净杠杆 |
| **D5 Implementation Feasibility** | `12%` | 代码复杂度、PyTorch/CUDA 依赖成熟度、与既有管道兼容度及 1–2 周可落地性 |
| **D6 Computational Cost Efficiency** | `10%` | 算力 ROI（`5.0` = 净省算力或 `< 1 GPU-h`/seed；`1.0` = 高昂算力开销） |
| **D7 Robustness** | `8%` | 对 `48a9e3d`（非对称 Birks、`16,489` 暗像素、Rényi 时间、`17/580 μm` SCT 涂抹）与跨种子波动的抗性贡献 |
| **D8 Statistical Validity** | `8%` | 对 `RN-LA`/OOF 无偏性、主任务零漂移与未修正 `raw Gate 1–5` 闭合的贡献 |
| **D9 Publication Potential** | `8%` | 冲击 NeurIPS/ICML/ICLR、PRL/PRD/JHEP 或 Nature MI/MLST 的独立成文潜力 |

### 1.2 12 项候选提案量化评估与排名总表（精确加权复核）

| 综合排名 | 提案编号与代号 | 方向 | D1 新颖 | D2 物理 | D3 信息 | D4 收益 | D5 可行 | D6 省算 | D7 鲁棒 | D8 统计 | D9 发表 | **加权总分 (/5.00)** | 归并协同角色与核心评语 |
| :---: | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :--- |
| **#1** | **P2: `MCS-UOT & PID-CoMM`** | Dir B | `5.0` | `5.0` | `5.0` | `5.0` | `4.5` | `4.5` | `4.0` | `4.0` | `5.0` | **`4.73`** | **头号核心架构突破**：粒子级 Highland-MCS 锥非平衡 OT 对齐直接击碎 `3×256d` 全局池化与全局 `InfoNCE` 最大瓶颈，低成本高回报 |
| **#2 (并列)** | **P4: `Carpe-RN-Scale`** | Dir E | `4.0` | `4.5` | `5.0` | `5.0` | `5.0` | `5.0` | `4.5` | `5.0` | `4.0` | **`4.69`** | **全盘必选先导底座（与 D-1 合一为 `Gen6TrainEngine`）**：`4×` 加速 + `9.5×` Kish $N_{\text{eff}}$ + 消除 `-12.1%` OOF 偏差，确定性最高、风险最低 |
| **#2 (并列)** | **D-2: `Spectral-Tail-HydraLoRA & Unbinned-INFERNO-v2`** | Dir D | `5.0` | `4.5` | `4.5` | `4.5` | `4.5` | `5.0` | `4.5` | `5.0` | `5.0` | **`4.69`** | **最高杠杆单点破冰（与 P6 合一为 `Gen6TailProfileStage2`）**：`< 0.8 h`/seed、数学保证 `0.0000` 主任务漂移，修复 Stage-2 `+0.00 pp` 与 `r=15` `Gate 1/2` |
| **#4** | **C-2: `TopoDecay-MIParT`** | Dir C | `4.5` | `5.0` | `4.5` | `4.5` | `4.5` | `4.5` | `3.5` | `4.0` | `4.5` | **`4.45`** | **重味 Charm 专克引擎**：修复 `pix_parent_tid` + 超度量 `True-LCAG` + 无双计数 `CleanFastMTT-v2` + 抗淹没正交读出，直打 `W184` 与高 $y$ 区 |
| **#5** | **C-1: `Pinpoint-HGPF-MaskNDIVE`** | Dir C | `5.0` | `5.0` | `4.5` | `5.0` | `3.0` | `3.5` | `5.0` | `3.5` | `5.0` | **`4.44`** | **高上限端到端微顶点架构**：直击 `Front30` `24.4 pp` 鸿沟与 `8,200` 暗噪危机，工程与匈牙利匹配调优难度中等偏高（与 P2 统一为 `MCS-HGPF-UOT`） |
| **#6 (并列)** | **D-1: `OrthoPLE-FAMO-WSD`** | Dir D | `4.0` | `4.0` | `4.5` | `4.0` | `5.0` | `5.0` | `4.5` | `4.5` | `4.0` | **`4.35`** | **优化与稳定性先导（与 P4 合一为 `Gen6TrainEngine`）**：根除 10-pass/双反传与 `lcag` 58% 梯度误伤，直降独立种子 `Gate 4 CV < 3.5%` |
| **#6 (并列)** | **P6: `DiffDigit-INFERNO`** | Beyond-5 | `4.5` | `5.0` | `4.5` | `4.0` | `3.5` | `4.0` | `5.0` | `4.5` | `4.5` | **`4.35`** | **`48a9e3d` 物理迁移护城河**：非对称 $e/h$ Birks + Rényi 时间 + `>0.24 MIP` 暗噪预门控 + 前向 `JVP`；前端响应层优先拆入 `Stage G6-0` 落地 |
| **#8** | **P1: `Pinpoint-SuperJEPA`** | Dir A | `4.5` | `4.5` | `5.0` | `4.0` | `4.0` | `3.5` | `4.5` | `4.5` | `5.0` | **`4.34`** | **混合无教师预训练旗舰**：首次激活 `252k Pure-SSL`，系统终结 Stage 328/329 低 FPR 诅咒（须先过等算力 `16 ep` Scratch 硬关） |
| **#9** | **B5-1: `Brem-Molière-KalmanNet`** | Beyond-5 | `5.0` | `5.0` | `4.5` | `3.5` | `4.0` | `5.0` | `4.0` | `3.5` | `4.5` | **`4.32`** | **极低算力高原创外科手术模块**：`< 2 ms`/批专治 `2.85 X_0`/步厚钨电子韧致辐射伪装 1-prong $\tau$ Kink，与 C-1/C-2 天然互补 |
| **#10** | **P3: `VarSurprise-Distill`** | Dir B | `4.5` | `4.5` | `4.5` | `4.0` | `4.0` | `4.5` | `4.0` | `4.0` | `4.5` | **`4.27`** | **大质量 `ScintOnly` 专属杠杆**：推理零额外开销将 `20.8 μm` 硅拓扑蒸馏至占 `75.7%` 事例的纯量能区，逃逸中微子 Surprise 物理优美 |
| **#11** | **B5-2: `Transport-Hydra & Broken-Cl(1,3)-GATr`** | Beyond-5 | `5.0` | `4.5` | `4.5` | `4.0` | `3.0` | `4.0` | `4.5` | `3.5` | `5.0` | **`4.20`** | **跨学科理论巅峰**：$(\Delta X/X_0, \Delta L/\lambda_I)$ 格林输运 SSM（天然免疫 `f_late` 伪影）+ Plücker 双向量几何代数；需严格 `FP32` 光锥数值防护 |
| **#12** | **P5: `TauShell-FMPE`** | Beyond-5 | `4.5` | `4.5` | `4.0` | `3.5` | `3.0` | `4.0` | `3.5` | `4.5` | `4.5` | **`3.96`** | **逆运动学后验与生成护栏**：解决 `FastMTT` 与 `raw Gate 2` 极有价值，但解析修复 `CleanFastMTT-v2` 可能先拿走大部分分类收益，宜排在主干突破之后 |

### 1.3 去重与系统收敛决策（12 项提案 $\to$ 3 大核心引擎 + 2 组可选正交扩展）

12 项提案并非零和竞争；经 [04_proposed_gen6_architecture.md](./04_proposed_gen6_architecture.md) 消重整合后，收敛为无冗余的单一统一架构 `PinpointGen6UnifiedNet`：

1. **核心引擎 I — 粒子级跨模态关联与微顶点衰变层级（`P2 + C-1 + C-2 + B5-1` $\to$ `MCS-HGPF-UOT` + `MaskNDIVE` + `TopoDecayReasoner` + 可选 `Brem-KalmanNet`）**：按 `Stage G6-1` 等参消融择优合入单一能量守恒粒子关联层，彻底消除 `3×256d` 全局池化，与 `README` / `03` / `04` / `fig1` 架构主干编号完全对齐；
2. **核心引擎 II — 高吞吐无偏优化与缩放底座（`P4 + D-1` $\to$ `Gen6TrainEngine` + `ObservableFiLM-TaskPLE` / `OrthoPLE-FAMO-WSD`）**：在工程实施顺序上于 `Stage G6-0 / G6-1` 强制先行落地，为全部后续架构 Pilot 释放 `3.5×–5×` 算力与真独立低方差基线；
3. **核心引擎 III — 主任务零漂移尾部适配与可微响应闭合（`D-2 + P6` $\to$ `Gen6TailProfileStage2` + `DifferentiablePinpointDigitizer`）**：打破 Stage-2 `+0.00 pp` 死局并闭合未修正 `raw Gate 1/2` 与 `48a9e3d` 迁移；
4. **正交扩展 A — 无标签混合预训练与覆盖迁移（`P1 + P3` $\to$ `Phase-0C SuperJEPA` + `M3-VarJEPA / LUPI`）**：严格按等算力 `16 ep` Scratch 门禁验证 `Pure-SSL (r == 14)` 与 `Front30 -> ScintOnly` 特权蒸馏净增益；
5. **正交扩展 B — 基础物理算子与质量壳生成反演（`B5-2 + P5` $\to$ `Transport-Hydra` / `Plücker-Cl(1,3)-GATr` / `TauShell-FMPE`）**：作为独立长线模块与顶会/顶刊支线并行验证，不阻塞 Mid-Term 旗舰冻结。

---

## 2. 三周期研究组合规划（Short / Mid / Long-Term Portfolio）

| 周期定位 | 实施窗口 | 纳入任务与提案组合 | 核心交付物与量化目标（预期值均为 `[Hypothesis]`） | 失败回退安全网 |
| :--- | :---: | :--- | :--- | :--- |
| **Short-Term**<br/>工程根治与最高 ROI 速赢 | **第 1–2 周** | • `Stage G6-0`（6 项物理/源码修补 + `pix_parent_tid` CSR + `StressGen6-Realistic` + `P6 >0.24 MIP` 暗噪预门控）<br/>• `P4 + D-1` 高吞吐加速栈（`O(1) FAMO + WSD`）<br/>• `D-2`（`Spectral-Tail-HydraLoRA + SOPA-pAUC + Unbinned-INFERNO-v2`） | 拿到诚实 `48a9e3d` 兼容基线；训练提速 **`3.5×–5×`**；一周内打破 Stage-2 `+0.00 pp` 死局并闭合 **`raw Gate 1/2`**，验证主任务 `0.0000` 漂移 | `D-2` 为零初始化残差，最差平滑退回 `Head-A`；`G6-0` 各项修复均有独立自动化单测验收 |
| **Mid-Term**<br/>核心架构、预训练与缩放主升浪 | **第 3–6 周** | • `P2`（`MCS-UOT & PID-CoMM`）+ `C-2`（`TopoDecay-MIParT + True-LCAG + CleanFastMTT-v2`）+ `C-1`（`Dark-PTv3 + MaskNDIVE + HGPflow` 精简合体）<br/>• `P1`（`Pinpoint-SuperJEPA + Pure-SSL r==14`）+ `P3`（`VarSurprise-Distill`）<br/>• `P4` 全量 **`2.55M` Zero-Weight WSD + $K=5$ OOF 退火 + `8M/18.5M/32M` IsoFLOP 缩放** + `Stage G6-3` **`r == 12` 单次盲测** | 全面突破 `Front30` `24.4 pp` 差距、`W184 Charm` 混淆与 `ScintOnly` 瓶颈；将 `Full T@1%` 推向 **`25–27%`**、`F30 T@1%` 推向 **`35–40%`**、$Z_{0,\text{sys}}^{2\text{t}}$ 推向 **`1.35–1.55σ`**，完成首套可投稿 Gen6 完整实验与盲测闭环 | 全部按 [05_controlled_experimental_roadmap.md](./05_controlled_experimental_roadmap.md) Stage G6-1 单因子门禁择优合入，任何未过 `p < 0.01` 或拖垮吞吐的分支立即 `Kill` 裁剪 |
| **Long-Term**<br/>基础物理算子与跨代范式探索 | **第 2–4 月** | • `B5-1`（`Brem-Molière-KalmanNet` 厚钨非高斯跳跃扩散滤波）<br/>• `B5-2`（`Transport-Hydra` $X_0/\lambda_I$ 纵深算子 + `Broken-Cl(1,3)-GATr`）<br/>• `P5`（`TauShell-FMPE` 质量壳流匹配后验与逐事例 $E_\nu$ 展开）<br/>• 迁移至合作组新版官方百万级 `Pinpoint_G4@48a9e3d+` MC 与未来真实束流无监督自适应 | 冲击 ML/物理双栖标杆论文；建立不依赖特定模拟版本的跨代通用固定靶中微子基础模型，并为最终 `Cal-A / Cut-B` 合作组 TDR 冻结做好准备 | 高度模块化，可作为独立论文分支推进，不影响 Mid-Term 旗舰冻结交付 |

---

## 3. 顶级发表战略（ML 顶会 / HEP 顶刊 / 跨探测器通用期刊三轨布局）

围绕同一套受控、可复现的 Gen6 代码与实验资产，按**三条互补发表赛道**拆解出清晰聚焦的论文矩阵，避免单篇堆砌过多异构组件导致叙事失焦。

### 3.1 赛道 A：顶级机器学习会议（NeurIPS / ICML / ICLR）

| 规划论文 | 核心提案支撑 | 核心科学声明（Target Claim） | 审稿人级必配消融与通用验证 | 与先驱文献的精确差异化 |
| :--- | :---: | :--- | :--- | :--- |
| **Paper M1** (*NeurIPS / ICML*)<br/>*Zero-Drift Low-Rank Tail Representation Adaptation for Extreme Rare-Event Discovery under Nuisance Uncertainty* | **`D-2 + P6 + P5`** | 在极低误报率（$\text{FPR} \le 10^{-3}$）与讨厌参数共存场景下，谱范数受限非对称低秩旁路（`Tail-HydraLoRA`）配合 HT 无偏 `SOPA-pAUC`、鞅二阶矩护栏与无分箱连续轮廓 Fisher（`Unbinned-INFERNO-v2`），可在**数学保证主任务零退化**的前提下打破冻结读出饱和并闭合密度比校准 | ① PINPOINT `2.55M` 上对比冻结头 / 全解冻 / 普通 LoRA / 谱受限 HydraLoRA；② 展示主任务 `0.0000` 漂移与 `raw Gate 1/2` 收敛；③ 补 1 个公开非 HEP 极端稀有检测基准（如金融欺诈/天文瞬变或 LHC Olympics 公开集）验证跨领域通用性 | 区别于 `HydraLoRA`（无谱界/无极低 FPR/无主任务零漂移保证）、`SOPA`（无重要性采样/鞅矩护栏）与 `INFERNO`（离散软直方图易空箱、无形状 `JVP`、非低秩旁路） |
| **Paper M2** (*ICLR / NeurIPS*)<br/>*Physics-Biased Unbalanced Optimal Transport and PID-Complete Teacher-Free Predictive Learning for Partially-Observed Multi-Modal Sensors* | **`P2 + P1 + P3`** | 在传感器覆盖严重不对称且存在无源物理信号（中性粒子）与不可约随机性的多模态系统中，融合随机输运锥 `MCS-UOT`、全信息分解无教师 `CoMM-SuperJEPA (SIGReg)`、截尾 `Tobit` 填补与异方差跨模态 `Surprise / LUPI`，同时突破低 FPR 尾区退化与覆盖缺失域迁移 | ① 信息论合成实验验证捕获 $R+U+S$（对比 `InfoNCE` 丢失 $U, S$）；② PINPOINT 等参 `B0..B4` 与 `A0..A4` 完整消融 + **等算力 `16 ep` Scratch 硬对照**；③ `test_mask_invariance == 0.0` 与 `Pure-SSL` 净增量曲线 | 区别于 `CoMM`/`FactorCL`（无非平衡 OT 粒子分解、无截尾饱和）、`SuperJEPA`/`LeJEPA`（单模态、未解 `0.1% FPR` 尾区与截尾观测）与 `UniDistill`（未结合 $\mathcal{H}_{\text{null}}$ 物理意外度） |
| **Paper M3** (*NeurIPS / ICLR*, Long-Term)<br/>*Material-Budget Quasiseparable State-Space Operators and Plücker-Clifford Geometric Algebra for Heavy-Target Particle Cascades* | **`B5-2 + B5-1`** | 将非均匀分层物理输运格林函数嵌入双向拟可分矩阵混合器（`Transport-Hydra`），并耦合可控对称破缺的 $\mathrm{Cl}(1,3)$ Plücker 双向量几何代数与非高斯跳跃-扩散神经卡尔曼滤波，实现线性复杂度、模拟时间伪影免疫与极端稀有拓扑高样本效率 | ① 对比无物质预算 `Hydra` vs $\Delta z$ vs $(\Delta X/X_0, \Delta L/\lambda_I)$；② 对比无破缺 `L-GATr` vs 可控破缺 `Plücker-GATr` 少样本效率曲线（`10%–100%`）；③ 4 模态厚钨非高斯滤波 `NAR` 跨能区 OOD（`10 GeV → 3 TeV`）泛化 | 区别于 `Hydra/Mamba-2`（纯均匀序列无物理输运衰减核）、`L-GATr`（无 Plücker 冲击参数双向量与固定靶束流/偶极场破缺）及 `KalmanNet`（无 Bethe-Heitler 跳跃与切向辐射锥） |

### 3.2 赛道 B：顶级高能物理实验与唯象期刊（PRL / PRD / JHEP / EPJC）

| 规划论文 | 核心提案支撑 | 核心物理故事与目标声明 | 必配物理验证与盲测标准 |
| :--- | :---: | :--- | :--- |
| **Paper H1** (*PRL / EPJC / PRD*)<br/>*End-to-End Particle-Flow Micro-Vertexing and Unbinned Discovery Sensitivity for HL-LHC Tau Neutrinos at FASER Upgrade / PINPOINT* | **`Gen6-P0 + P2 + C-1 + C-2 + P4 + D-2`** | 首次系统揭示并修复重钨混合靶中微子探测器中的 4 大核心物理/重建瓶颈（全局池化、`pix_parent_tid` 谱系断链、厚钨电子韧致辐射与 $W^{184}$ Charm 混淆、`16,489` 暗噪截断与 `dbbdb51` 伪影），以单一统一粒子流微顶点网络将 `Front30` 效率大幅推近硅真值极限，并在全量 `2.55M` 数据上刷新 2 吨 HL-LHC 含全套率+形系统误差的 $\nu_\tau$ 发现灵敏度 $Z_{0,\text{sys}}^{2\text{t}}$ | 必须在洁净未触碰 **`Gen6-Holdout-Int (r == 12, 250k)`** 单次盲测闭合全部 5/5 ATLAS 原始门、诚实 `17/580 μm` SCT 与 `StressGen6-Realistic`、双先验（`mc8588_exact` + `stage330_fiducial`）与分 $\tau$ 衰变道效率分解 |
| **Paper H2** (*PRD / JHEP*)<br/>*Rare-Event Neural Scaling Laws, Unbiased Out-of-Fold Importance Sampling, and Mass-Shell Flow Inversion for Collider Neutrino Physics* | **`P4 + P5 + P1`** | 首次建立高能物理极端稀有信号（$S/B \sim 3\times 10^{-3}$）跨几何覆盖分区的异质神经缩放定律，实证并数学修复迭代硬负挖掘中的样本内偏差（`-12.1%`）与动态 `RN-LA` 契约，并展示无模拟采样质量壳流匹配（`TauShell-FMPE`）在不可见 $\nu_\tau$ 动量反演与逐事例 $E_\nu$ 能量展开中的精确后验覆盖 | 完整 $3\times 4$ IsoFLOP 双曲面拟合图、`In-Sample vs K=5 OOF vs 2.55M Full` 严格统计对比、5D 质量壳后验 `Hermans SBC` 覆盖率与逐事例 $E_\nu$ 展开偏差检验 |

### 3.3 赛道 C：跨探测器 / 跨实验通用方法论期刊（Nature Machine Intelligence / MLST / JINST / CPC）

提炼 Pinpoint-Gen6 四项独立于特定探测器几何的科学智能基础范式，构建跨大型科学装置的直接迁移矩阵（可作为跨实验方法旗舰论文投稿 *Nature Machine Intelligence* 或 *Machine Learning: Science and Technology (MLST)*）：

| Gen6 通用科学智能抽象 | 核心解决的共性实验物理难题 | 直接可迁移的国际大型实验装置与对应物理靶点 |
| :--- | :--- | :--- |
| **1. `MCS-UOT` 非平衡最优传输带电/中性分解 + `Front30 → ScintOnly` 特权蒸馏** | 高密采样/稀疏采样混合探测器中，带电径迹与中性簇射混叠及局部高精度子探测器覆盖不全 | • **FASER$\nu$2 & SND@LHC**：乳胶/硅微顶点段 $\to$ 下游钨-闪烁体/铁量能器迁移<br/>• **ATLAS / CMS HGCAL & Calo-Track PF**：内层硅径迹与高粒度量能器中性 $\pi^0/\gamma$ 解混<br/>• **DUNE Near Detector（ND-LAr + TMS）**：高分辨液氩区特权蒸馏至粗采样下游磁谱仪 |
| **2. `Brem-Molière-KalmanNet` 非高斯厚物质跳跃-扩散神经算法滤波** | 高 $Z$ 辐射介质中电子 Bethe-Heitler 灾难性辐射与 Molière 大角尾伪装成短寿命重味衰变折角 | • **LHCb VELO / Upgrade II & Belle II**：射频箔/像素层内低能电子辐射与 $B/D/\tau$ 1-prong 折角分离<br/>• **SHiP / FASER$\nu$2 / 缪子对撞机**：高密铅/钨靶内电子与重轻子/长寿命暗粒子（LLP）单叉折角甄别 |
| **3. 零泄漏 `Tobit-SuperJEPA + 分域 SIGReg` 半监督截尾传感器预训练** | 真实探测器存在光电倍增管/SiPM 饱和截断、通道暗噪及海量无标签束流/宇宙线数据无法被纯 MC 监督预训练利用 | • **DUNE / ICARUS / SBND LArTPC**：在海量真实宇宙线与束流无标签数据上做无坐标捷径电离填补预训练<br/>• **IceCube / KM3NeT**：DOM 光电倍增管饱和截尾下的无标签高能中微子拓扑预训练 |
| **4. 主任务零漂移 `Spectral-Tail-HydraLoRA + Unbinned-Profile-INFERNO-v2`** | 通用多类基础模型既要服务常规校准/重建，又要在极低误报（`0.1% FPR`）与强探测器系统误差下最大化发现显著度 | • **ATLAS / CMS 稀有希格斯双产生 ($HH$) / 暗物质 / BSM 搜寻**：在不破坏全局对象标记器校准的前提下，针对单一高系统误差信号区做零漂移无分箱轮廓似然低秩微调 |

### 3.4 实验里程碑与论文成稿依赖矩阵

| 论文代号 | 依赖完成的实验门禁（见 [05_controlled_experimental_roadmap.md](./05_controlled_experimental_roadmap.md)） | 所需数据盲测级别 | 预计成稿窗口 |
| :---: | :--- | :--- | :---: |
| **Paper M1** | `Stage G6-0` + `Pilot-2 (D-2 + P6-Tail)` + 1 项公开非 HEP 基准验证 | `Gen6-Val-Dev (r == 11)` 即可支撑方法论投稿（无需提前消耗 `r == 12`） | 第 3–4 周 |
| **Paper M2** | `Stage G6-0` + `Pilot-3 (P2)` + `Pilot-5 (P1 + Pure-SSL)` + `Pilot-6 (P3)` + 信息论合成验证 | `Gen6-Val-Dev (r == 11)` + `Pure-SSL (r == 14)` | 第 5–6 周 |
| **Paper H1** | `Stage G6-2` 旗舰 $M=4$ 独立种子 + `Stage G6-3` 全量闭合 | 必须完成 **`Gen6-Holdout-Int (r == 12, 250k)`** 一次性盲测（`Cal-A/Cut-B` 保持封存留待合作组 TDR） | 第 6–7 周 |
| **Paper H2** | `Stage G6-2` $3\times 4$ IsoFLOP 扫描 + Pass-1 OOF 三方对照 + `Pilot-7 (P5)` | `Gen6-Val-Dev (r == 11)` + `Gen6-Holdout-Int (r == 12)` 同步复用冻结旗舰输出 | 第 7–9 周 |
| **Paper M3 / Track C** | `Pilot-4b (B5-1)` + `Pilot-8 (B5-2)` + 跨模拟版本 `v6_clean_v3` / `48a9e3d+` 迁移验证 | 非封存 `r <= 14` + 公开跨实验模拟基准 | 第 3–4 月 |
