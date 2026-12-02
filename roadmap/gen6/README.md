# Pinpoint-Gen6 Research & Engineering Blueprint

> **项目目标**：面向 **FASER Upgrade / PINPOINT** 混合靶中微子探测器（15 层（`6 Front + 6 Interm + 3 IPT`）`20.8 × 22.8 μm` 硅像素径迹器 + 54 站钨/闪烁体量能器 + 3 通道 DAMPE 侧翼 + 95/100 mm 下游磁谱仪），突破 Gen5 `E5-0B` 架构、预训练、尾部优化与算力效率瓶颈，全面提升 `1%` 与 `0.1% FPR` 极低误报率下的稀有 $\nu_\tau$ CC / $W^{184}$ Charm 鉴别能力与真实 2 吨 HL-LHC 无分箱发现显著度 $Z_{0,\text{sys}}^{2\text{t}}$，同时保持通用 4 类味校准、亚毫米主/次级顶点重建与 `Pinpoint_G4@48a9e3d` 物理迁移鲁棒性。
>
> **合规与盲态状态（2026-12-02）**：本目录全部 7 份核心设计文档均为只读审计与研究规划产出，**未启动任何训练或 HTCondor/Kubeflow 作业**；对永久封存集 **`Cal-A (r=16..17)`、`Cut-B (r=18..19)`、`Confirm (shards/100..149)`、`sealed_truth_meta/`** 及原始 `r == 15` 预测文件保持 **0 次访问**（`seal_violations = 0`）。所有 `r == 15` 数值仅引自 Stage 337 已归档摘要；未实测的 Gen6 模型性能与 FLOPs 严格标注为 **`未测量`** 或 **`[Hypothesis]`**。

---

## 1. 交付物总索引（Deliverables `01`–`07` 与 4 幅英文技术图）

### 1.1 七大核心研究与工程文档

| 编号 | 文件 | 定位与核心内容 |
| :---: | :--- | :--- |
| **01** | [01_current_architecture_and_bottleneck_audit.md](01_current_architecture_and_bottleneck_audit.md) | **现状架构、物理与历史统计深度审计**：逐行源码与 `Pinpoint_G4 (dbbdb51 → 48a9e3d)` 审计；系统回答 Q1–Q6；16 项文档-代码不符表；Stage 97/328/329 历史失败根因复盘；`n=2` 预训练种子混杂与 Pass-1 `-12.1%` 样本内挖掘偏置取证；全量数据治理账本。 |
| **02** | [02_comprehensive_literature_review.md](02_comprehensive_literature_review.md) | **2024–2026 前沿文献全景综述**：覆盖 Direction A–E 与 Beyond-5-Directions 共 **70 组去重深度条目（95+ 篇实时核验文献）**；含统一英文 Mermaid 分类学图谱、6 张方向对比矩阵与 Pinpoint-Gen6 迁移风险矩阵。 |
| **03** | [03_candidate_research_proposals.md](03_candidate_research_proposals.md) | **12 项发散候选研究提案**：涵盖 `P1–P6`、`C-1/C-2`、`D-1/D-2`、`B5-1/B5-2`，每项含完整 15 项规格（数学公式、防泄漏规程、最小消融与失败判据）及重叠消解映射。 |
| **04** | [04_proposed_gen6_architecture.md](04_proposed_gen6_architecture.md) | **统一 Gen6 架构蓝图（`PinpointGen6UnifiedNet`）**：三大非冗余核心引擎、7 阶可微物理层级流、E5-0B 全模块 `Keep/Fix/Redesign/Remove` 处置表、三档嵌套规模（`Gen6-S 8.0M / Gen6-M 18.5M / Gen6-L 32.0M`）与 10 项正交 `Gen6Config` 开关。 |
| **05** | [05_controlled_experimental_roadmap.md](05_controlled_experimental_roadmap.md) | **受控实验路线图与数据治理宪章**：`G6-0 → G6-1 (8 Pilots) → G6-2 (Composition + 3×4 IsoFLOP) → G6-3 (48a9e3d + r==12)` 四阶门控；6 条反混杂铁律；4 维记分卡；Go/Pivot/Kill 门槛；HTCondor + Kubeflow `~254 GPU-h` 预算与 `Gen6-Holdout-Int (r==12)` 宪章。 |
| **06** | [06_prioritisation_and_publication_strategy.md](06_prioritisation_and_publication_strategy.md) | **优先级量化排序与三轨发表战略**：12 项提案 9 维加权排序（`#1 P2 4.73`, `#2 tie P4 & D-2 4.69`）；Short/Mid/Long-Term 组合与回退安全网；ML 顶会（M1–M3）、HEP 顶刊（H1–H2）与跨实验方法论（Track C）三轨论文规划。 |
| **07** | [07_implementation_ready_technical_design.md](07_implementation_ready_technical_design.md) | **面向编码代理的工程实施规范**：上游兼容补丁精确行号、`src/analysis/flavour/gen6/` 目录树、Python 3.12 / PyTorch 2.7 `TypedDict` 接口契约、损失/优化/WSD YAML 规格、`Gen6SealAuditGuard` 与 5 套自动化测试套件。 |

### 1.2 四幅英文架构与路线图图表及复现脚本

| 文件路径 | 图表内容 |
| :--- | :--- |
| [figures/fig1_e50b_vs_gen6_architecture.png](figures/fig1_e50b_vs_gen6_architecture.png) | E5-0B vs `PinpointGen6UnifiedNet` 端到端架构与信息瓶颈对照图 |
| [figures/fig2_hierarchical_particle_decay_flow.png](figures/fig2_hierarchical_particle_decay_flow.png) | 7 阶可微物理层级流（`Raw Hits → Dark-Safe Clusters → Tracklets/Sub-Showers → MCS-HGPF-UOT Particles → FP64 NDIVE Vertices/Kinks → True-LCAG → Event/Tail`） |
| [figures/fig3_three_phase_training_and_tail_adaptation.png](figures/fig3_three_phase_training_and_tail_adaptation.png) | 三阶段训练管线（Phase-0C `SuperJEPA` → Phase-1 `WSD + OOF RN-LA` → Phase-2 零漂移 `Spectral-Tail-HydraLoRA + Unbinned INFERNO-v2`）与梯度/Lipschitz 边界 |
| [figures/fig4_controlled_experimental_roadmap_and_scaling.png](figures/fig4_controlled_experimental_roadmap_and_scaling.png) | 四阶门控实验路线图（`G6-0..G6-3`）与 $3 \times 4$ 二维 IsoFLOP 缩放矩阵 |
| [scripts/generate_gen6_figures.py](scripts/generate_gen6_figures.py) | 上述 4 幅 300-DPI 英文图表的完全可复现绘图脚本 |

---

## 2. E5-0B 源码与物理审计核心发现（`[Verified Fact]`）

1. **精确规模与工程吞吐**：`PinpointGen5UnifiedNet` 实测主干 **`7,775,409`** 参数（总计 `7,925,399`，含冻结 Stage-2 `149,990`；Phase-0B 丢弃头 `289,133`）；H100 MIG 上训练吞吐仅 **`245 evt/s`**、峰值 VRAM 仅 **`7.42 GB` (`15.8%`)**，因 `PerBranchEMAGradCapper` 10-pass/双次 backward、高频 `.item()/.any()` 同步、CPU 端 CSR 散射与 `3×` 重复 `pairwise_skew_dca_fp64`，存在 **`3.5×–6.0×`** 纯工程加速空间。
2. **数据缩放与头颈部空间**：Clean `RN-LA` 同架构缩放呈陡峭斜率——`200k / 400k / 800k` 对应 `Full T@1%` **`10.42% → 14.17% → 18.11%`**（`E5-0B` 预训练后达 **`20.53%`**，`r == 15` 冻结集成 **`21.41%` / `Z0_sys,2t = 1.0986σ`**），但 `Dev-Train` 尚有 **`1.75M`** 非硅 bulk 未用；`Front30_obs` 盲测 **`30.35%`** 距离硅真值起源上界 `E2-I`（**`54.77%`**）仍有 **`24.4 pp`** 架构鸿沟；Stage-2 冻结 `StratumRoutedNPHeadV3` 在 `r == 15` 上相对 Stage-1 `Head-A` 净增益为 **`+0.00 pp`**。
3. **关键源码与物理迁移缺陷（强制前置修补）**：`e2_interm` 截断 `st_h[:, :18, :]` 丢失 5/6 中间块；`calorimeter_desat.py:1293` 读错键名致 $(p_{\mu,x}, p_{\mu,y}) = 0$；CSR 缺失 `pix_parent_tid`；`FastMTT_4d` 仅单迹且双计 $p_T$；`48a9e3d` 存在无条件双重饱和（压顶 `9,102.5 PE`）、`FaserSD.cc:46` 无涂抹磁谱仪、`dbbdb51` `f_late > 2.5 ns` 径迹多重性伪影及真实 `PixDark=1e-5`（`16,489` 暗像素/事例）挤爆 `4096` 截断风险。
4. **统计与治理纠偏**：新测出 Pass-1 样本内硬负入选率压低 **`-12.1%`**（`ScintOnly Top-5%`: `4.402% vs 5.009%`）；`E5-0B` “`10×` 方差压缩”仅来自 `n = 2` 独立预训练主干；“13 模型 4 家族集成”给 `AttnReg`/`ZeroMHA` 严格赋权 **`0.0%`**，且单独 4 种子 `E5-0B` 在 `r == 15` 6/8 指标反超（`Z0_sys,2t = 1.1019σ vs 1.0986σ`）。因此 Gen6 聚焦**单一强模型家族 + $M = 4$ 颗完全独立端到端种子**。

---

## 3. 统一架构（`PinpointGen6UnifiedNet`）、算力预算与数据治理宪章

### 3.1 三大核心引擎与三档嵌套规模

1. **核心引擎 I — 粒子级跨模态关联与微顶点衰变层级（`P2 + C-1 + C-2 + B5-1`）**：以暗噪预门控（`>0.24 MIP`）+ 投影 Hilbert `PTv3` + `MaskFormer`（48 径迹 / 8 顶点与 1-Prong Kink 槽）+ `IEEE-FP64 NDIVE-Billoir` 升级硅端；以 **`MCS-HGPF-UOT`**（Highland-MCS 散射锥 + 5 步 `FP32` 对数域非平衡 Sinkhorn / 能量守恒超图粒子流，显式分离带电径迹 $E/p$ 与中性 $\pi^0/\gamma$）取代 `3×256d` 全局池化；经单次 `FP64 64×64` 异面线 DCA 的 **`TopoDecayReasoner`**（`MIParT` + 超度量 `True-LCAG` + 7 节点 `Topographs` + 无双计数 `CleanFastMTT-v2` + 正交抗淹没读出 $[\mathbf{z}_{\text{iso}}\|\mathbf{z}_{\text{bulk}}\|\mathbf{z}_{\text{kin}}]$）输出高层物理表征。
2. **核心引擎 II — 高吞吐无偏优化与缩放底座（`P4 + D-1`）**：**`Gen6TrainEngine` + `ObservableFiLM-TaskPLE`**——单反传 $\mathcal{O}(1)$ `PrimaryFlooredEMAFAMO`、`Muon(2D) + AdamW(LLRD=0.85)`、`WSD`（全量 `2.55M` 零权重流式稳态 $\to$ $K=5$ 折外 OOF 动态 `RN-LA` 退火）、GPU CSR 散射 + 8 档静态桶 `torch.compile`，支撑三档嵌套缩放 **`Gen6-S (~8.0M)` / `Gen6-M (~18.5M)` / `Gen6-L (~32.0M)`**。
3. **核心引擎 III — 主任务零漂移尾部适配与可微物理响应（`D-2 + P6`）**：**`DifferentiablePinpointDigitizer` + `Gen6TailProfileStage2`**——冻结全部 Stage-1 主权重 $W_0$（数学保证 `0.0000` 主任务漂移），仅在顶层挂载谱范数受限 **`Spectral-Tail-HydraLoRA`**（`r=16, ||ΔW||_2 <= 0.25`），以 HT 双带 `SOPA-pAUC` + 鞅尾护栏 + 真实形状切向 `Unbinned-Profile-INFERNO-v2` 直接提升 `0.1% FPR`、`raw Gate 1/2` 与 $Z_{0,\text{sys}}^{2\text{t}}$。
4. **正交扩展开关**：`Phase-0C Pinpoint-SuperJEPA`（`Pure-SSL r==14` + `Sophon-44` + 分域 `SIGReg` + `Tobit` + `DINOv3 Gram`）、`M3-VarJEPA Surprise + Front30→ScintOnly LUPI`、`Brem-Molière-KalmanNet`、`5D TauShell-FMPE`、`Transport-Hydra + Broken-Cl(1,3)-GATr`。

### 3.2 四阶算力预算与数据治理宪章

- **总预算（`[Hypothesis]` 基于 `4×` 加速估算）**：**`~254 GPU-h`**（`~12–14` 天并行墙钟，峰值 VRAM `<= 30 GB`）：`G6-0 (~14 h)` $\to$ `G6-1 8 Pilots (~99 h)` $\to$ `G6-2 Composition + 3×4 IsoFLOP + 4 Indep. Seeds (~125 h)` $\to$ `G6-3 48a9e3d + r==12 (~16 h)`。
- **数据治理宪章（`Gen6SealAuditGuard` 运行时强拦截）**：
  - **开放训练与校准**：`Gen6-Train (r=0..9, 2,547,939)`、`Gen6-Pure-SSL (r=14, 251,978, 0 真值列)`、`Gen6-Screen (r=10, 252,980)`、`Gen6-Val-Dev (r=11, 252,653)`；
  - **新洁净内部单次盲测**：**`Gen6-Holdout-Int (r == 12 \setminus \text{Tune2k}, 250,000)`**（`0o444` 只读封存，仅在 Stage G6-3 提交 SHA-256 冻结清单并获人工授权后单次解封）；`r == 13 \setminus \text{Tune6k} (246,000)` 休眠备用；
  - **永久退役与最高封存**：**`r == 15` 永久退役**（已在 Stage 337 消费）；**`Cal-A (r=16..17)`、`Cut-B (r=18..19)`、`Confirm (shards/100..149)` 永久封存、0 次访问**。

---

## 4. 按角色推荐阅读路径

| 读者角色 | 推荐阅读顺序 | 重点关注内容 |
| :--- | :--- | :--- |
| **HEP 物理学家 / 合作组审稿人** | `README` $\to$ [`01`](01_current_architecture_and_bottleneck_audit.md) (§1.4, §5–6) $\to$ [`04`](04_proposed_gen6_architecture.md) (§2) $\to$ [`05`](05_controlled_experimental_roadmap.md) (§3, §5) $\to$ [`06`](06_prioritisation_and_publication_strategy.md) (§3.2–3.3) | `Pinpoint_G4 (dbbdb51→48a9e3d)` 物理审计、7 阶可微粒子流-微顶点层级、2t $Z_{0,\text{sys}}^{2\text{t}}$ 记分卡、`r==12` 盲测治理与 PRL/PRD 论文规划 |
| **ML 研究员** | `README` $\to$ [`02`](02_comprehensive_literature_review.md) (§0, §7) $\to$ [`03`](03_candidate_research_proposals.md) (§0 + 重点提案) $\to$ [`06`](06_prioritisation_and_publication_strategy.md) (§1, §3.1) $\to$ [`05`](05_controlled_experimental_roadmap.md) (§1–2) | 70 条目 2024–2026 文献图谱、12 项原创数学提案（`MCS-UOT`、`PID-CoMM`、`SuperJEPA`、`Tail-HydraLoRA`、`Transport-Hydra`）、9 维排序与 NeurIPS/ICML/ICLR 论文设计 |
| **Coding Agent / 工程实施者** | `README` $\to$ [`07`](07_implementation_ready_technical_design.md) (全文) $\to$ [`04`](04_proposed_gen6_architecture.md) (§1, §3–5) $\to$ [`05`](05_controlled_experimental_roadmap.md) (§1.2, §4) | 上游 C++/Py 兼容补丁行号、`src/analysis/flavour/gen6/` 目录树与 `TypedDict` 接口、5 套自动化防泄漏测试、Stage G6-0 启动门禁与 HTCondor/Kubeflow 调度规程 |
