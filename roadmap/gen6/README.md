# Pinpoint-Gen6 Research & Engineering Blueprint

> [!IMPORTANT]
> **2026-12-10 正式研究与投产主线切换至 `Gen7.3-Ultra`（`HEAD = 30a1d49`）**：经独立零上下文 `gemini-4-neon-xhigh` Line-1-to-EOF 终审（`#936` Group A + `#942` R2，`0` critical，`26/26` 核心文件签署 `pre_train_audit_signoff.json`）及双版本单测（`95/95` PyTorch `2.7.1` + `42/42` PyTorch `2.3.1`，`14/14` 历史 `config_sha256()` 比特一致），`Gen7.3-Ultra` 已正式合入主仓库并在未见 `r11_dev_val`（`N=252,667`）上于 **15/15 核心物理与顶点指标** 全面击败所有历史基线（含 `Gen7.2b`、`pilot_p0b`、`p0_clean_b16x8`、`pilot_a_ft`；`OOF_ECE = 0.0101–0.0127`），同时在 H100 NVL 上实测实现 **`67.3×` 训练 / `106.8×` 评估 / `31.0×` 端到端 8-epoch 加速**（`2h31m` vs `78.0h`，`0` NaN）。现行正式投产 Wave 1A–1D 矩阵、`Gen7.4` 物理前沿与封存解封阶梯请以 **[09_gen73_ultra_formal_research_plan.md](./09_gen73_ultra_formal_research_plan.md)** 为准（`seal_violations = 0`）。

> **项目目标与 Priority #1 主线**：面向 **FASER Upgrade / PINPOINT** 混合靶中微子探测器（15 层（`6 Front + 6 Interm + 3 IPT`）`20.8000 × 22.8000 μm`、`10 μm` 厚无磁场 `G4_Si` ALICE ITS3 CMOS 硅像素径迹器 + 54 站钨/闪烁体量能器 + 3 通道 DAMPE 侧翼 + 95/100 mm 下游磁谱仪），将 **Priority #1 — 原生 `20.8 × 22.8 μm` 全像素分辨率完整利用（`Engine 0`，见 [08_full_pixel_resolution_study.md](./08_full_pixel_resolution_study.md) 与 [fig5_full_pixel_resolution_pipeline.png](./figures/fig5_full_pixel_resolution_pipeline.png)）** 确立为最高优先级突破主线，并与粒子级跨模态关联、高吞吐无偏优化和零漂移尾部闭合（`Engines I–III`）并行推进，全面提升 `1%` 与 `0.1% FPR` 下的稀有 $\nu_\tau$ CC / $W^{184}$ Charm 鉴别与真实 2 吨 HL-LHC 无分箱发现显著度 $Z_{0,\text{sys}}^{2\text{t}}$，同时守住通用 4 类味校准、亚 `10–65 μm` 微顶点重建与 `Pinpoint_G4@48a9e3d` 物理迁移鲁棒性。
>
> **强制性训练前独立子代理逐行代码与物理审计红线（Hard Gate `G6-Audit` / `G1–G7`）**：自动化单元测试（6 套测试套件）是**必要条件，但绝非充分条件**。在向 HTCondor / Kubeflow 提交**任何**正式训练、预训练或大规模特征提取作业之前，所有新增或修改的 C++/Python 模块**必须**由一名**全新启动、零作者上下文（fresh subagent）**的独立审计代理执行 **Line 1 至 EOF 逐行审阅**，逐字交叉核验官方 `Pinpoint_G4` 源码、官方样本管线及仓库兄弟模块，全部通过 `G1–G7` 并签署 `pre_train_audit_signoff.json` 后方可投放算力（零豁免）。
>
> **合规与盲态状态（2026-12-02）**：本目录全部 **8 份核心设计文档**与 **5 幅英文图表**均为只读审计与研究规划产出，**未启动任何训练或 HTCondor/Kubeflow 作业**；对永久封存集 **`Cal-A (r=16..17)`、`Cut-B (r=18..19)`、`Confirm (shards/100..149)`、`sealed_truth_meta/`** 及原始 `r == 15` 预测文件保持 **0 次访问**（`seal_violations = 0`）。所有 `r == 15` 数值仅引自 Stage 337 已归档摘要；未实测的 Gen6 模型性能与 FLOPs 严格标注为 **`未测量`** 或 **`[Hypothesis]`**。

---

## 1. 交付物总索引（Deliverables `01`–`09` 与 5 幅英文技术图）

### 1.1 九大核心研究与工程文档（含现行 `Gen7.3-Ultra` 正式投产计划 `09` 与 Priority #1 全像素专题 `08`）

| 编号 | 文件 | 定位与核心内容 |
| :---: | :--- | :--- |
| **09 (现行正式计划)** | **[09_gen73_ultra_formal_research_plan.md](./09_gen73_ultra_formal_research_plan.md)** | **`Gen7.3-Ultra` 正式研究与投产执行计划（`HEAD=30a1d49`）**：核验 `r11_dev_val` 15/15 全胜实测表与 H100 NVL 10-spec 吞吐/MFU（`67.3×` Train / `106.8×` Eval / `31.0×` E2E `2h31m`）；规定 **Wave 1A–1D** 精确投产运行矩阵与 Condor/Kubeflow 算力分配（`765k M=3` 去混杂、`2.55M` 全量 `12-ep` 旗舰、原生 `bf16` Phase-0C 与隔离 AMD `MI100` 压测、Phase-2 v3 零漂移尾部与冻结 `r10` 标定/异构集成）；明确 4 项基于 `Pinpoint_G4` 实证的 **`Gen7.4`** 物理前沿、去混杂守则与五阶封存解封阶梯。 |
| **08 (P0)** | **[08_full_pixel_resolution_study.md](./08_full_pixel_resolution_study.md)** | **Priority #1 全像素分辨率深度专题研究（`Engine 0`）**：`Pinpoint_G4@dbbdb51/48a9e3d` 与 `r=0..9` 原始 ROOT 实测；证明 `>75%` $\tau$ 子体处于像素节距主导区（`61.3 GeV` $\to$ `7.3 μm` MCS、IP `8.7/5.8 μm`）；量化 E5-0B `16×–470×` 劣化与 `20.6%–74.7%` 截断；澄清 **`10 μm` 薄硅零单层倾角物理边界**；定型无损 `R3` 表示与 `Engine 0` 全像素前端及 `G1–G7` 训练前逐行审计规范。 |
| **01** | [01_current_architecture_and_bottleneck_audit.md](./01_current_architecture_and_bottleneck_audit.md) | **现状架构、物理与历史统计深度审计**：逐行源码与 `Pinpoint_G4 (dbbdb51 → 48a9e3d)` 审计；新增 `20.8 × 22.8 μm` 全像素分辨率毁灭台账；系统回答 Q1–Q6；文档-代码不符表；Stage 97/328/329 历史失败根因复盘；`n=2` 预训练混杂与 Pass-1 `-12.1%` 偏置取证；全量数据治理账本。 |
| **02** | [02_comprehensive_literature_review.md](./02_comprehensive_literature_review.md) | **2014–2026 前沿文献全景综述（重点 2024–2026）**：整合 **Priority #1 Direction P0（13 项新条目 + 交叉增强 `A17/C7/C11`）** 与 Direction A–E、Beyond-5 共 **83 组去重深度条目（120+ 篇实时核验文献）**；含英文 Mermaid 分类图谱、7 张主对比矩阵与 Pinpoint-Gen6 迁移风险矩阵。 |
| **03** | [03_candidate_research_proposals.md](./03_candidate_research_proposals.md) | **16 项发散候选研究提案**：含 **Part 0 Priority #1 全像素四项提案（`P0-PixA/B/C/D`）** + 原 12 项提案（`P1–P6`、`C-1/C-2`、`D-1/D-2`、`B5-1/B5-2`），每项含完整 15 字段规格及 `Engine 0 + Engines I–III` 收敛映射。 |
| **04** | [04_proposed_gen6_architecture.md](./04_proposed_gen6_architecture.md) | **统一 Gen6 架构蓝图（`PinpointGen6UnifiedNet`）**：以 **Priority #1 `Engine 0`（原生 `20.8×22.8 μm` 全像素前端）** 驱动三大非冗余核心引擎（`Engines I–III`）、7 阶可微物理层级流、三档嵌套规模（全像素 `Engine 0 + Engines I–III`: **`Gen6-S 11.0M / Gen6-M 21.5M / Gen6-L 35.5M`**；质心基线 `8.0M / 18.5M / 32.0M`）与正交 `Gen6Config` 因果开关（含 `Branch P0-A/B/C/D`）。 |
| **05** | [05_controlled_experimental_roadmap.md](./05_controlled_experimental_roadmap.md) | **受控实验路线图、强制训练前审计与数据治理宪章**：置顶 **Hard Gate `G6-Audit (G1–G7)`**；`G6-0 (~16 h) → G6-1 (12 Pilots: Engine 0 ~60 h + Engines I–III ~99 h) → G6-2 (~146 h) → G6-3 (~19 h)` 四阶门控；总预算 **`~340 GPU-h`**；无损 `R3` EOS **`~51–63 GB`**；`Gen6-Holdout-Int (r==12\Tune2k)` 治理宪章。 |
| **06** | [06_prioritisation_and_publication_strategy.md](./06_prioritisation_and_publication_strategy.md) | **16 项提案优先级量化排序与三轨发表战略**：Python 精确至 `0.0001` 复核 16 项提案 9 维加权排序（`#1 P0-PixB 4.90`, `#2 tie P0-PixA/C 4.81`, `#4 P0-PixD 4.75`, `#5 P2 4.73`, `#6 tie P4/D-2 4.69`）；旗舰 **Paper P0**（`PRL / Nature Physics` 或 `NeurIPS Spotlight`）+ 三轨论文矩阵。 |
| **07** | [07_implementation_ready_technical_design.md](./07_implementation_ready_technical_design.md) | **面向编码代理的工程实施规范**：置顶 **Section 0 `G1–G7` 独立子代理训练前审计阻断规程**；`R3` 双表提取器精确 `20.8000×22.8000 μm` 补丁、`Pinpoint-EDmamba`、`SmartPixStampNet`、`PA-FlatFormer (4D-nD-RoPE)`、`Ray-Sheared Foveal-DeepCore`、`Triplet-Kink GNN`、无地板 `FP64 NDIVE-Billoir-v2`、`DiffSensor` 及 **6 套自动化测试套件**（新增 `test_gen6_full_pixel_resolution.py`）。 |

### 1.2 五幅英文架构与路线图图表及复现脚本

| 文件路径 | 图表内容 |
| :--- | :--- |
| **[figures/fig5_full_pixel_resolution_pipeline.png](./figures/fig5_full_pixel_resolution_pipeline.png)** | **Priority #1 全像素分辨率物理尺度阶梯（`3.86 μm → 9,748 μm`）、真 $\tau$ 簇留存对比、`Engine 0` 架构流与强制 `G1–G7` 训练前独立子代理审计横幅** |
| [figures/fig1_e50b_vs_gen6_architecture.png](./figures/fig1_e50b_vs_gen6_architecture.png) | E5-0B vs `PinpointGen6UnifiedNet` 端到端架构与信息瓶颈对照图 |
| [figures/fig2_hierarchical_particle_decay_flow.png](./figures/fig2_hierarchical_particle_decay_flow.png) | 7 阶可微物理层级流（`Raw Hits → Dark-Safe Clusters → Tracklets/Sub-Showers → MCS-HGPF-UOT Particles → FP64 NDIVE Vertices/Kinks → True-LCAG → Event/Tail`） |
| [figures/fig3_three_phase_training_and_tail_adaptation.png](./figures/fig3_three_phase_training_and_tail_adaptation.png) | 三阶段训练管线（Phase-0C `SuperJEPA` → Phase-1 `WSD + OOF RN-LA` → Phase-2 零漂移 `Spectral-Tail-HydraLoRA + Unbinned INFERNO-v2`）与梯度/Lipschitz 边界 |
| [figures/fig4_controlled_experimental_roadmap_and_scaling.png](./figures/fig4_controlled_experimental_roadmap_and_scaling.png) | 四阶门控实验路线图（`G6-0..G6-3`）与 $3 \times 4$ 二维 IsoFLOP 缩放矩阵 |
| [scripts/generate_gen6_figures.py](./scripts/generate_gen6_figures.py) | 上述 5 幅 300-DPI 英文图表的完全可复现绘图脚本 |

---

## 2. 核心物理审计与 E5-0B 源码诊断发现（`[Verified Fact]`）

1. **Priority #1 发现 — 像素节距主导的高能物理体制 vs E5-0B `16×–470×` 分辨率毁灭**：
   - `Pinpoint_G4` 在 `Hits/pixelHits` 中 **100% 无损保存**全部 `15` 层 `20.8000 × 22.8000 μm`（`10 μm` 厚无磁场 `G4_Si`，`12,788 × 8,596 × 15 = 16.49` 亿像素）原始像素与 `edep`。因 `Front30` $\nu_\tau$ 带电子体中位动量达 **`61.3 GeV`**，单模组 `Front30`（`2.967 X_0`）Highland MCS 横向位移仅 **`7.3 μm`**（$E > 21.5\text{ GeV}$ 即低于 `20.8 μm` 节距，**`>75%`** $\tau$ 子体受像素节距而非钨板散射主导），理论 2 平面 IP 误差仅 **`8.7 μm`（`dbbdb51`） / `5.8 μm`（`48a9e3d` `3.0 μm` 扩散质心 `6.00 → 3.86 μm`）**，使中位 `24.7 μm` 1-prong $d_0$（`86.7% < 150 μm`）呈 `3–10σ`、中位 `4.9 mrad` 拐折呈 `8.6σ`、中位 `54.6 μm` 3-prong 间距（`50.0% < 50 μm`）可拆解。
   - E5-0B 在下游逐级摧毁了这一分辨力：`geometry_p0.py:455` 产生 `+9.6/+11.2 μm` 边缘漂移；`max_pix=2048` 静默截断丢弃 **`20.57%`**（`48a9e3d PixDark=1e-5` 下 **`76.29%`**）真 $\tau$ 簇；`ACORN (384)` 丢弃 **`74.70%`**；`extract_tracklets_gpu (64/平面 + p=8 GeV -> 388 μm 窗)` 丢弃 **`74.21%`**；`DifferentiablePVSVFitter` 硬加 **`150 μm`** 方差地板致盲 `86.7%` 1-prong $\tau$；`FISTA` 粗栅格化至 **`2,000 μm`**；`Stream B` 1D 排序 `4:1` 混池产生中位 **`9,748 μm`** 模糊。
   - **`10 μm` 薄硅物理边界澄清**：由于硅厚仅 `10 μm` 且 `B = 0 T`，前向径迹（中位 $\theta = 18.1\text{ mrad}$）单层几何横向扫掠仅 `0.18 μm`（P90 `0.74 μm`），**严禁套用 CMS `100 μm` 单平面倾角/$p_T$ 回归**；2D 像素戳网络锁定为亚像素质心精修、`<55 μm` 合并 2/3-径迹拆簇、同像素 `2× MIP dE/dx` 标记与 `48a9e3d` `16,489` 单像素暗噪剥离。
2. **精确规模、工程吞吐与数据缩放空间**：`PinpointGen5UnifiedNet` 实测主干 **`7,775,409`** 参数（总计 `7,925,399`）；H100 MIG 吞吐仅 **`245 evt/s`**、峰值 VRAM 仅 **`7.42 GB` (`15.8%`)**，存在 **`3.5×–6.0×`** 纯工程加速空间。Clean `RN-LA` 同架构缩放 `200k / 400k / 800k` 对应 `Full T@1%` **`10.42% → 14.17% → 18.11%`**（`E5-0B` 预训练 **`20.53%`**，`r == 15` 冻结集成 **`21.41%` / `Z0_sys,2t = 1.0986σ`**），尚余 **`1.75M`** 非硅 bulk 未用；`Front30_obs` 盲测 **`30.35%`** 距硅真值上界 `E2-I`（**`54.77%`**）有 **`24.42 pp`** 架构鸿沟；Stage-2 冻结 `NP` 头相对 Stage-1 净增 **`+0.00 pp`**。
3. **关键源码缺陷与统计治理纠偏**：修复 `e2_interm` `[:18]` 截断、`calorimeter_desat.py:1293` 键名 Bug、缺失 `pix_parent_tid`、`FastMTT_4d` 双计 $p_T$、`48a9e3d` 无条件二次饱和（`9,102.5 PE`）、`FaserSD.cc:46` 无涂抹磁谱仪及 `f_late` 伪影。实测 Pass-1 样本内硬负入选率偏低 **`-12.1%`**；`E5-0B` “`10×` 方差压缩”系 `n=2` 混杂；13 模型 4 家族集成给 `AttnReg`/`ZeroMHA` 赋权 **`0.0%`** 且单独 4 种子 `E5-0B` 在 `r == 15` 6/8 指标反超（`1.1019σ vs 1.0986σ`），故 Gen6 收敛为**单一强家族 + $M \ge 4$ 颗完全独立端到端种子**。

---

## 3. 统一架构（`Engine 0` + `Engines I–III`）、算力预算与数据治理宪章

### 3.1 四大非冗余核心引擎与 16 项提案量化排名总览

1. **核心引擎 0（Priority #1）— 原生 `20.8 × 22.8 μm` 全像素前端（`P0-PixB #1 [4.90]`, `P0-PixA #2 [4.81]`, `P0-PixC #2 [4.81]`, `P0-PixD #4 [4.75]`）**：无损 `R3` 双表 `mmap_dir` + 精确节距锁 $\to$ `Pinpoint-EDmamba (86.4K)` + 零真值 `Cross-Plane SRD` + `2.0 μm PixelJEPA` $\to$ `SmartPixStampNet 7×7 MDN`（零单层倾角幻觉）$\to$ 纯 PyTorch `PA-FlatFormer (4D-nD-RoPE)` / `Projective-HEPTv2` + `Ray-Sheared Foveal-DeepCore (4×6×64×64 @ 20.8 μm)` $\to$ `ETX4VELO` 共享击中 `Triplet-Kink GNN` + 无地板 `IEEE-FP64 NDIVE-Billoir-v2` + $X_0(z)$ 材料感知 Kink + **`0.091–0.155 mrad`**（$Y$ 偏转面 `0.100 / 0.155 mrad`）`IPT-Spec` 缝合 + `DiffSensor-FullPix` 可微 CMOS 共训。
2. **核心引擎 I — 粒子级跨模态关联与微顶点衰变层级（`P2 #5 [4.73]`, `C-2 #8 [4.45]`, `C-1 #9 [4.44]`, `B5-1 #13 [4.32]`）**：`Split-MCS-HGPF-UOT`（5 步 `FP32` 对数域半松弛 Dustbin Sinkhorn，分离带电 $E/p$ 与中性 $\pi^0/\gamma$）+ 单次 `FP64` DCA `TopoDecayReasoner`（`MIParT` + 超度量 `True-LCAG` + `CleanFastMTT-v2` + 正交抗淹没读出）+ 可选 `Brem-Molière-KalmanNet`。
3. **核心引擎 II — 高吞吐无偏优化与缩放底座（`P4 #6 [4.69]`, `D-1 #10 [4.35]`）**：`Gen6TrainEngine + ObservableFiLM-TaskPLE`——单反传 $\mathcal{O}(1)$ `PrimaryFlooredEMAFAMO`、`Muon(2D) + AdamW(LLRD=0.85)`、`WSD`（全量 `2.55M` 零权重流式 $\to$ $K=5$ OOF 动态 `RN-LA` 退火）、GPU CSR 散射 + 8 档静态桶 `torch.compile`，支撑三档嵌套缩放——全像素 `Engine 0 + Engines I–III`: **`Gen6-S (~11.0M)` / `Gen6-M (~21.5M)` / `Gen6-L (~35.5M)`**（质心基线 `8.0M / 18.5M / 32.0M`）。
4. **核心引擎 III — 主任务零漂移尾部适配与可微物理响应（`D-2 #6 [4.69]`, `P6 #10 [4.35]`）**：冻结 Stage-1 主权重 $W_0$（数学保证 `0.0000` 主任务漂移），顶层挂载谱范数受限 **`Spectral-Tail-HydraLoRA`**（`r=16, ||ΔW||_2 <= 0.25`），以 HT 双带 `SOPA-pAUC` + 预缓存物理形状切向 `Unbinned-Profile-INFERNO-v2` 闭合 `0.1% FPR`、`raw Gate 1/2` 与 $Z_{0,\text{sys}}^{2\text{t}}$。
5. **正交扩展开关**：扩展 A（`P1 #12 [4.34]` `Phase-0C SuperJEPA` + `P3 #14 [4.27]` `M3-VarJEPA Surprise + LUPI`）；扩展 B（`B5-2 #15 [4.20]` `Transport-Hydra + Broken-Cl(1,3)-GATr` + `P5 #16 [3.96]` `TauShell-FMPE`）。

### 3.2 四阶算力预算、无损 `R3` 存储与数据治理宪章

- **总算力预算（`[Hypothesis]` 基于 `4×` 加速估算，Python 精确求和）**：**`~340 GPU-h`**（`~15–18` 天并行墙钟，峰值 VRAM `<= 30 GB`，`Engine 0` 单活性批仅 `~1.45–2.0 GB` 适配 `MIG 1g.12gb`）：
  - **`G6-Audit`（前置零豁免）**：每阶段投产前独立新子代理逐行源码 + `Pinpoint_G4` 对账 + 6 套单测全绿并签署 `pre_train_audit_signoff.json`；
  - **`Stage G6-0 (~16 GPU-h)`** $\to$ **`Stage G6-1 (~159 GPU-h)`**（**Priority #1 `Engine 0` 4 Pilots = `~60 h`** [`0A 8h / 0B 16h / 0C 16h / 0D 20h`] + 并行 `Engines I–III` 8 Pilots = `~99 h`）$\to$ **`Stage G6-2 (~146 GPU-h)`**（组合 `28 h` + OOF 3-way `16 h` + `3×4` IsoFLOP `60 h` + 旗舰 `M=4` 独立种子 `42 h`）$\to$ **`Stage G6-3 (~19 GPU-h)`**（完整 `48a9e3d` 压力测试 + `r==12` 单次盲测）。
- **无损 `R3` `mmap_dir` 存储包络**：`r <= 14` 全量无损 `R3` 新增 EOS 总占用 **`~51–63 GB`**（较原质心 `~38 GB` 仅增 `+12.7–24.6 GB`，相对 EOS `1.6 PB` 剩余空间占比 `< 0.004%`；其中 `Gen6-Train 2.55M` 硅 `R3` 仅 `21.96 GB [dbbdb51] / 30.12 GB [48a9e3d]`，单进程主机 RSS `< 3.5 GB`）。
- **数据治理宪章（`Gen6SealAuditGuard` 运行时强拦截）**：
  - **开放训练与校准**：`Gen6-Train (r=0..9, 2,547,939)`、`Gen6-Pure-SSL (r=14, 251,978, 0 真值列)`、`Gen6-Screen (r=10, 252,980)`、`Gen6-Val-Dev (r=11, 252,653)`；
  - **新洁净内部单次盲测**：**`Gen6-Holdout-Int (r == 12 \setminus \text{Tune2k}, 250,000)`**（`0o444` 只读封存，仅在 Stage G6-3 冻结 SHA-256 并获人工授权后单次解封）；**`Gen6-Reserve-Holdout (r == 13 \setminus \text{Tune6k}, 246,000)`** 休眠备用；
  - **永久退役与最高封存**：**`r == 15` 永久退役**；**`Cal-A (r=16..17)`、`Cut-B (r=18..19)`、`Confirm (shards/100..149)` 永久封存、0 次访问**。

---

## 4. 按角色推荐阅读路径

| 读者角色 | 推荐阅读顺序 | 重点关注内容 |
| :--- | :--- | :--- |
| **HEP 物理学家 / 合作组审稿人** | `README` $\to$ **[`08`](./08_full_pixel_resolution_study.md)** $\to$ [`01`](./01_current_architecture_and_bottleneck_audit.md) (§1.4, §5–6) $\to$ [`04`](./04_proposed_gen6_architecture.md) (§2) $\to$ [`05`](./05_controlled_experimental_roadmap.md) (§0, §3, §5) $\to$ [`06`](./06_prioritisation_and_publication_strategy.md) | 像素节距受限物理与 `10 μm` 薄硅边界、E5-0B `16×–470×` 分辨率毁灭审计、`Engine 0` 微顶点-拐折物理流、强制 `G6-Audit`、`r==12` 盲测治理与 **Paper P0** 规划 |
| **ML 研究员** | `README` $\to$ **[`08`](./08_full_pixel_resolution_study.md)** $\to$ [`02`](./02_comprehensive_literature_review.md) (§0, §1B, §7) $\to$ [`03`](./03_candidate_research_proposals.md) (Part 0 + §0) $\to$ [`06`](./06_prioritisation_and_publication_strategy.md) | 83 条目（120+ 篇）前沿文献图谱、16 项原创提案（`P0-PixA/B/C/D`、`MCS-UOT`、`PID-CoMM`、`Tail-HydraLoRA`、`SuperJEPA`）、精确 9 维排序与顶会/顶刊发表设计 |
| **Coding Agent / 工程实施者** | `README` $\to$ [`07`](./07_implementation_ready_technical_design.md) (§0 强制 `G1–G7` + 全文) $\to$ **[`08`](./08_full_pixel_resolution_study.md)** (§4–5) $\to$ [`04`](./04_proposed_gen6_architecture.md) $\to$ [`05`](./05_controlled_experimental_roadmap.md) (§0, §1.2, §4) | **独立新子代理 `G1–G7` 训练前逐行审计规程**、`R3` 双表提取器精确节距补丁、`src/analysis/flavour/gen6/` 接口契约与 6 套自动化防泄漏/全像素测试套件 |
