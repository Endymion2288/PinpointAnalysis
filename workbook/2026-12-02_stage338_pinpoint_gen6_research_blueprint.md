# Stage 338 报告：Pinpoint-Gen6 独立研究、源码物理审计、前沿文献调研与统一技术蓝图

**盲法与封存合规声明（`Gen6SealAuditGuard` — 纯规划与只读审计阶段，零训练作业）**：本阶段聚焦 Pinpoint-Gen6 体系化研究设计与工程规格定型，全程保持**严格只读审计**，未提交任何 GPU 训练、HTCondor 或 Kubeflow 作业。对永久封存评估分割 **`Cal-A (r = chunk_id % 20 in 16..17)`、`Cut-B (r in 18..19)`、`Confirm (shards/100..149)`、`sealed_truth_meta/`** 以及原始 `dev_holdout_csr.npz` / `dev_holdout_index.parquet` / `holdout_r15_preds.npz` 执行 **0 次读取与访问**（`seal_violations = 0`）；所有 `r == 15` 历史数值仅引自 Stage 337 已归档报告与聚合 JSON 摘要，严禁用于超参搜索或模型选型。全套规划与规范文档落盘于仓库根目录 [roadmap/gen6/](../roadmap/gen6/README.md)。

**认识论与未测量标签规范**：全文严格区隔 **`[事实 / Observed fact]`**（源码、运行日志、Polars 非封存索引及 Stage 331–337 归档实测）、**`[混杂或未验证声明 / Confounded or Unverified]`**（历史阶段存在混杂因素的声称）与 **`[假设 / Hypothesis]`**（面向 Gen6 的机理预测与预期增益）；凡尚未实测的项目（如 Gen6 新架构实际训练精度、精确单事例 GFLOPs 及封存集指标）一律显式标注为 **`未测量`**，不得以推测替代实测。

---

## 阶段目标

承接 Stage 337 `Dev-Holdout (r == 15)` 单发盲测圆满闭合（`19/21` PASS，`Full T@1% = 21.41%`，`2t Z0_sys,2t = 1.0986σ`），在不启动任何大规模正式训练的前提下，为 **Pinpoint-Gen6** 完成全链条顶层研究设计与工程蓝图定型，回答并闭合五项核心验收目标：

1. **深度源码与探测器物理审计（Q1–Q6）**：以 `src/analysis/flavour/gen5/`、`src/analysis/flavour/{s4,nextgen,gen4}/` 与 `Pinpoint_G4 (dbbdb51 → 48a9e3d)` 源码为准，精准定位 `E5-0B` 的架构瓶颈、功能 Bug、模拟迁移风险、GPU 吞吐浪费以及历史 SSL/JEPA/课程失败和统计声称混杂的真实根因。
2. **2024–2026 前沿文献体系化调研**：覆盖 Direction A–E 与 Beyond-5-Directions，完成实时网络核验、去重与 10 字段深析，严防杜撰引用，建立向 Pinpoint 迁移的理论与工程坐标。
3. **发散创新提案与单一强家族架构收敛**：针对审计定位的每一项真实瓶颈提出原创可证伪方案，消解模块重叠并收敛为单一可扩展统一架构 `PinpointGen6UnifiedNet` 及可直接交付编码代理的软件接口规范。
4. **受控因果实验路线与数据治理重构**：制定消除 Gen5 历史混杂源（缺等算力对照、共享预训练主干、`In-Sample Pass-1` 偏置、跨硬件混算精度）的四阶门控实验路线图（`G6-0 → G6-3`）、算力预算及启用洁净 **`Gen6-Holdout-Int (r == 12 \setminus \text{Tune2k})`** 的新数据治理宪章。
5. **优先级排序与顶级发表规划**：建立多维度透明量化排序矩阵与 ML 顶会 / HEP 顶刊 / 跨实验方法论三轨发表战略。

---

## 工作内容

1. **源码、探测器物理与历史统计深度审计（Deliverable 1）**：
   - 逐行审计 `PinpointGen5UnifiedNet`（`7,775,409` trunk / `7,925,399` total）全部模块、张量形状、前向耗时与 `Pinpoint_G4@48a9e3d` vs `dbbdb51` 物理差异，形成 16 项“文档-代码不符表”与 6 项强制前置 Bug 清单。
   - 代码级复盘 Stage 97 MAE、Stage 328 `PinpointSSL-JEPA`、Stage 329 `PinpointSSL-v2` / 合成手术崩塌及 Stage 331–337 全系列消融；利用 Polars 对齐 `pass1_dev_train_scores.parquet` 与 `train80k_ht_csr.npz` 定量查明 Pass-1 样本内硬负压低偏置；形成 [01_current_architecture_and_bottleneck_audit.md](../roadmap/gen6/01_current_architecture_and_bottleneck_audit.md)。
2. **前沿文献实时核验与去重整合（Deliverable 2）**：
   - 对 2017–2026 年（重点 2024–2026）高水平 ML 与 HEP 文献进行实时检索、arXiv/DOI 核验与作者/会议逐条复核，去重整合为 **70 组深度 10 字段条目（覆盖 95+ 篇核验文献）**，绘制统一英文 Mermaid 方法分类图、6 张方向主对比矩阵与 Pinpoint-Gen6 迁移风险矩阵，输出 [02_comprehensive_literature_review.md](../roadmap/gen6/02_comprehensive_literature_review.md)。
3. **12 项发散研究提案与统一架构收敛（Deliverables 3 & 4）**：
   - 覆盖 6 大方向产出 12 项 15-字段数学化提案（[03_candidate_research_proposals.md](../roadmap/gen6/03_candidate_research_proposals.md)），并消除三处核心功能重叠，收敛为单一统一家族 `PinpointGen6UnifiedNet` 的 **3 大核心引擎 + 10 项正交 `Gen6Config` 开关 + 三档嵌套缩放（`8.0M / 18.5M / 32.0M`）**，输出 [04_proposed_gen6_architecture.md](../roadmap/gen6/04_proposed_gen6_architecture.md)。
4. **受控实验路线图、优先级排序与编码技术规范（Deliverables 5, 6, 7 & README）**：
   - 设计 `G6-0 → G6-1 (8 Pilots) → G6-2 (Composition + 3×4 IsoFLOP) → G6-3 (48a9e3d + r==12)` 四阶门控实验方案、6 条反混杂铁律、4 维记分卡、HTCondor + Kubeflow `~254 GPU-h` 编排与新数据治理宪章（[05_controlled_experimental_roadmap.md](../roadmap/gen6/05_controlled_experimental_roadmap.md)）。
   - 完成 12 项提案 9 维精确加权排序与三轨顶级发表战略（[06_prioritisation_and_publication_strategy.md](../roadmap/gen6/06_prioritisation_and_publication_strategy.md)）。
   - 输出上游兼容补丁行号、`src/analysis/flavour/gen6/` 目录树、Python 3.12 / PyTorch 2.7 `TypedDict` 接口、5 套自动化防泄漏测试套件规范（[07_implementation_ready_technical_design.md](../roadmap/gen6/07_implementation_ready_technical_design.md)）及总索引入口 [roadmap/gen6/README.md](../roadmap/gen6/README.md)。

---

## 详细数据

### 1. E5-0B 源码、物理与统计实测基线汇总 `[事实 / Observed fact]`

| 审计维度 | 实测指标与精确数值 | 源码 / 产物依据 |
| :--- | :--- | :--- |
| **模型参数量分解** | `PinpointGen5UnifiedNet` 主干 **`7,775,409`**（量能 `2,204,138` / 硅双流 `1,864,376` / 谱仪 `296,304` / 融合与 MoE `2,644,984` / Stage-1 头 `765,607`）；冻结 Stage-2 NP 头 **`149,990`**；**总计 `7,925,399`**（Phase-0B 丢弃头 `289,133`；死头 `sally_head` 占 `68,115`）；`AttnReg 7.997M`、`ZeroMHA 8.106M` | `unified_spconv_moe_pvsi.py`, `phase0b_relational_pretrain.py` |
| **硬件吞吐与显存利用** | H100 MIG (`e5_0b_800k_s45.json`)：`3,250 s/ep`、`520 ms/step`、吞吐 **`245 evt/s`**、峰值 VRAM **`7.42 GB` (`15.8%`)**；E5-0B 单事例精确 FLOPs：**`未测量`** | `e5_0b_800k_s45.json`, `losses_and_health.py` |
| **纯净 `RN-LA` 数据缩放** | 同架构 `Unified` 无预训练 `200k / 400k / 800k`：`Full T@1%` = **`10.42% → 14.17% → 18.11%`**（每翻倍 `+3.75 / +3.94 pp`），`Kish N_eff`: `67.0k → 76.5k → 267.3k`；尚余 **`1.75M`** 非硅 bulk 未用 | Stage 334–336 `Dev-Val (r==11)` JSON |
| **`E5-0B` 预训练与盲测** | `E5-0B` 4 种子均值（`Dev-Val`）：`Full T@1%` = **`20.53 ± 0.07%`**（注意实际仅 `n=2` 独立预训练主干）、`Full T@0.1%` = **`8.59%`**、`F30 PV XY` = **`0.196 mm`**；Stage 337 `r == 15` 盲测（13 模型集成）：`Full T@1%` = **`21.41%`**、`Full T@0.1%` = **`9.05%`**、`F30 T@1%` = **`30.35%`**（vs `E2-I` 硅真值上界 **`54.77%`**，差距 **`24.42 pp`**）、`2t Z0_sys,2t` = **`1.0986σ`**（单独 4 种子 `E5-0B`: **`1.1019σ`**，`Full T@0.1%` = **`9.35%`**） | Stage 336/337 报告与 `step4d_holdout_r15_results.json` |
| **Pass-1 样本内挖掘偏置** | Polars 对齐 `pass1_dev_train_scores.parquet`（`2,459,739` 例）与 `train80k_ht_csr.npz`：`ScintOnly` 背景 `Top-5%` 样本内入选率 **`4.402%` vs 样本外 `5.009%`（`-12.1%`）**；`InBore` **`4.567%` vs `5.005%`（`-8.8%`）** | `01_current_architecture_and_bottleneck_audit.md` §6.1 |
| **物理偏移与功能 Bug** | 未重标 `48a9e3d` Birks 致 `Full T@1%` 跌 **`-17.13 pp`**；`dbbdb51` `f_late > 2.5 ns` 含单迹 `30.4% vs ~0%` 伪影；`48a9e3d` 无条件双重饱和压顶 **`9,102.5 PE`**；真实 `PixDark=1e-5` 产生 **`16,489`** 暗像素/事例（`~8,200` 过阈）冲击 `N_MAX_CLUSTERS = 4096`；Stage-2 冻结 `NP` 头在 `r == 15` 相对 `Head-A` 净增 **`+0.00 pp`**；`r == 15` `Gate 1 = 0.0623`、`raw Gate 2 = 3.4479`（`adj = 1.7274`） | `Pinpoint_G4@dbbdb51/48a9e3d`, `calorimeter_desat.py:1293`, `unified_spconv_moe_pvsi.py:2234` |
| **Gen6 实机训练与精度收益** | Gen6 新架构实际训练后的 `Full/F30 T@1%/0.1%`、单事例 GFLOPs、`Z0_sys,2t` 及封存集 `Cal-A / Cut-B` 指标 | **`未测量`**（本阶段零训练、零解封） |

### 2. 12 项候选研究提案 9 维加权评分总表（总分 `/5.00`） `[事实 / Observed fact]`

| 排名 | 提案编号与代号 | 方向 | D1 新颖 (`12%`) | D2 物理 (`14%`) | D3 信息 (`10%`) | D4 收益 (`18%`) | D5 可行 (`12%`) | D6 省算 (`10%`) | D7 鲁棒 (`8%`) | D8 统计 (`8%`) | D9 发表 (`8%`) | **加权总分** | 收敛归属 |
| :---: | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :--- |
| **#1** | **P2: `MCS-UOT & PID-CoMM`** | Dir B | `5.0` | `5.0` | `5.0` | `5.0` | `4.5` | `4.5` | `4.0` | `4.0` | `5.0` | **`4.73`** | 引擎 I (`MCS-HGPF-UOT`) |
| **#2** | **P4: `Carpe-RN-Scale`** | Dir E | `4.0` | `4.5` | `5.0` | `5.0` | `5.0` | `5.0` | `4.5` | `5.0` | `4.0` | **`4.69`** | 引擎 II (`Gen6TrainEngine`) |
| **#2** | **D-2: `Spectral-Tail-HydraLoRA & Unbinned-INFERNO-v2`** | Dir D | `5.0` | `4.5` | `4.5` | `4.5` | `4.5` | `5.0` | `4.5` | `5.0` | `5.0` | **`4.69`** | 引擎 III (`Gen6TailProfileStage2`) |
| **#4** | **C-2: `TopoDecay-MIParT`** | Dir C | `4.5` | `5.0` | `4.5` | `4.5` | `4.5` | `4.5` | `3.5` | `4.0` | `4.5` | **`4.45`** | 引擎 I (`TopoDecayReasoner`) |
| **#5** | **C-1: `Pinpoint-HGPF-MaskNDIVE`** | Dir C | `5.0` | `5.0` | `4.5` | `5.0` | `3.0` | `3.5` | `5.0` | `3.5` | `5.0` | **`4.44`** | 引擎 I (`PTv3+MaskNDIVE+UOT`) |
| **#6** | **D-1: `OrthoPLE-FAMO-WSD`** | Dir D | `4.0` | `4.0` | `4.5` | `4.0` | `5.0` | `5.0` | `4.5` | `4.5` | `4.0` | **`4.35`** | 引擎 II (`ObservableFiLM-TaskPLE`) |
| **#6** | **P6: `DiffDigit-INFERNO`** | Beyond-5 | `4.5` | `5.0` | `4.5` | `4.0` | `3.5` | `4.0` | `5.0` | `4.5` | `4.5` | **`4.35`** | 引擎 III (`DifferentiableDigitizer`) |
| **#8** | **P1: `Pinpoint-SuperJEPA`** | Dir A | `4.5` | `4.5` | `5.0` | `4.0` | `4.0` | `3.5` | `4.5` | `4.5` | `5.0` | **`4.34`** | 扩展 A (`Phase-0C SuperJEPA`) |
| **#9** | **B5-1: `Brem-Molière-KalmanNet`** | Beyond-5 | `5.0` | `5.0` | `4.5` | `3.5` | `4.0` | `5.0` | `4.0` | `3.5` | `4.5` | **`4.32`** | 引擎 I 可选滤波 |
| **#10** | **P3: `VarSurprise-Distill`** | Dir B | `4.5` | `4.5` | `4.5` | `4.0` | `4.0` | `4.5` | `4.0` | `4.0` | `4.5` | **`4.27`** | 扩展 A (`Surprise + LUPI`) |
| **#11** | **B5-2: `Transport-Hydra & Broken-Cl(1,3)-GATr`** | Beyond-5 | `5.0` | `4.5` | `4.5` | `4.0` | `3.0` | `4.0` | `4.5` | `3.5` | `5.0` | **`4.20`** | 扩展 B（长线物理算子） |
| **#12** | **P5: `TauShell-FMPE`** | Beyond-5 | `4.5` | `4.5` | `4.0` | `3.5` | `3.0` | `4.0` | `3.5` | `4.5` | `4.5` | **`3.96`** | 扩展 B（逆运动学后验） |

### 3. Gen6 四阶算力预算与数据分区账本

#### 3.1 四阶算力与显存预算表（`[假设 / Hypothesis]`，基于 `4×` 加速估算）

| 阶段 | 核心执行范围 | 预估峰值 VRAM | 执行平台 | 预计 GPU-h（NVIDIA 等效） | 预计并行工期 |
| :--- | :--- | :---: | :--- | ---: | :---: |
| **Stage G6-0** | 升级 CSR 缓存 + `Gen6-P0` 4 独立种子（`8/16 ep` Scratch + Phase-0B）+ `StressGen6-Realistic` | `10–14 GB` | Kubeflow NV + HTCondor | `~14 GPU-h` | `1.5 天` |
| **Stage G6-1** | 8 项单因子正交 Pilot（每项 $M=3$ 独立种子 + 内部对照，固定 `800k`） | `11–18 GB` | HTCondor GPU + Kubeflow NV/MI100 | `~99 GPU-h` | `4–5 天` |
| **Stage G6-2** | 优胜累加组合（`~22 h`）+ OOF 三方对照（`~15 h`）+ $3\times 4$ IsoFLOP（`~52 h`）+ 旗舰 $M=4$ 独立种子（`~36 h`） | `16–30 GB` | HTCondor H100/A100 主力 | `~125 GPU-h` | `5–6 天` |
| **Stage G6-3** | `StressGen6-Realistic` + `v6_clean_v3` + 5-syst + 2k Wilks / 1k Hermans + **`r == 12` 单次盲测** | `14–22 GB` | Kubeflow NV + 20-core CPU | `~16 GPU-h` | `1.5 天` |
| **总计** | **完整 Gen6 研发、缩放律与盲测闭环** | **`<= 30 GB`** | **HTCondor + Kubeflow 协同** | **`~254 GPU-h`** | **`~12–14 天`** |

#### 3.2 `MC 10085–10088` Gen6 数据分区治理账本 `[事实 / Observed fact]`

| 分区名称 | `chunk_id % 20` | 精确规模（非空） | Gen6 合法用途与访问权限 |
| :--- | :---: | ---: | :--- |
| **`Gen6-Train`** | `0..9` (`5` 模折) | `2,547,939`（`F30: 86,112`, $\nu_\tau$: `229,986`） | 开放读写训练：全量 `2.55M` 流式或 $K=5$ 折外 OOF 挖掘 |
| **`Gen6-Screen`** | `10` | `252,980`（`F30: 8,539`, $\nu_\tau$: `22,999`） | 开放校准专用（温度 $T$、CARL、二次变形、EB Pull、Tong/CRC 切点），禁反传 |
| **`Gen6-Val-Dev`** | `11` | `252,653`（`F30: 8,540`, $\nu_\tau$: `22,998`） | 开放日常消融、Pilot 筛选与记分卡对比 |
| **`Gen6-Holdout-Int`** | **`12 \setminus \text{Tune2k}`** | **`250,000`**（Gen5 接触 `0` 次） | **`0o444` 只读封存**：Gen6 冻结并获人工授权后唯一一次内部独立盲测 |
| **`Gen6-Reserve-Holdout`** | **`13 \setminus \text{Tune6k}`** | `246,000`（+`6k` 回归锚） | `6k` 作跨代回归对照；`246k` 休眠备用 |
| **`Gen6-Pure-SSL`** | **`14`** | `251,978`（`F30: 8,420`, **`0` 真值列**） | 纯无标签自监督（`P1`）与无标签特征蒸馏（`P3`）专用 |
| **`RETIRED r == 15`** | `15` | `252,000` | **永久退役**（已在 Stage 337 单次解封），严禁用于 Gen6 选型或新盲测 |
| **`SEALED Cal-A / Cut-B`** | `16..17` / `18..19` | `1,006` 文件（`~1.006M`，**`未测量`**） | **最高级永久封存**，仅留合作组论文/TDR 终版书面授权解封 |

### 4. 本阶段仓库产物路径清单 `[事实 / Observed fact]`

- 总索引入口：[roadmap/gen6/README.md](../roadmap/gen6/README.md)
- Deliverable 1（现状与瓶颈审计）：[roadmap/gen6/01_current_architecture_and_bottleneck_audit.md](../roadmap/gen6/01_current_architecture_and_bottleneck_audit.md)
- Deliverable 2（前沿文献全景综述，70 条目 / 95+ 核验文献）：[roadmap/gen6/02_comprehensive_literature_review.md](../roadmap/gen6/02_comprehensive_literature_review.md)
- Deliverable 3（12 项发散候选研究提案）：[roadmap/gen6/03_candidate_research_proposals.md](../roadmap/gen6/03_candidate_research_proposals.md)
- Deliverable 4（统一 Gen6 架构蓝图）：[roadmap/gen6/04_proposed_gen6_architecture.md](../roadmap/gen6/04_proposed_gen6_architecture.md)
- Deliverable 5（受控实验路线图与治理宪章）：[roadmap/gen6/05_controlled_experimental_roadmap.md](../roadmap/gen6/05_controlled_experimental_roadmap.md)
- Deliverable 6（优先级排序与三轨发表战略）：[roadmap/gen6/06_prioritisation_and_publication_strategy.md](../roadmap/gen6/06_prioritisation_and_publication_strategy.md)
- Deliverable 7（编码代理工程技术规范）：[roadmap/gen6/07_implementation_ready_technical_design.md](../roadmap/gen6/07_implementation_ready_technical_design.md)
- 4 幅英文图表与复现脚本：`roadmap/gen6/figures/fig{1..4}_*.png`、`roadmap/gen6/scripts/generate_gen6_figures.py`
- 阶段报告：[workbook/2026-12-02_stage338_pinpoint_gen6_research_blueprint.md](./2026-12-02_stage338_pinpoint_gen6_research_blueprint.md)

---

## 阶段性结论

### 已有数据与源码证据支持的事实结论 `[事实 / Observed fact]`

1. **性能瓶颈的真实物理与工程分布已代码级查明**：`E5-0B` 在 `ScintOnly_obs`（75.7% 观测事例；真几何无局部硅覆盖合计 90.2%，含进入 `InBore-Muon_obs` 部分）首要受限于 `1.75M` 未使用非硅 bulk 与 `7.78M` 参数容量；在 `Front30`（3.38% 事例）首要受限于 `3×256d` 全局池化融合、全局 `InfoNCE` 丢失模态独有/协同信息、离散固定锥前端与缺失 `pix_parent_tid`（距 `E2-I` 上界尚余 `24.42 pp`）；在工程侧因 10-pass/双反传梯度截断与 CPU 散射导致 H100 MIG 仅利用 `15.8%` VRAM 与 `245 evt/s`。
2. **历史 SSL 失败与多家族集成声称已彻底清算**：Stage 328 JEPA 退化源于 `~2.0M` 微顶点分支零预训练 + `675 μm` GMM 下限 + LLRD 饿死底层，而非 JEPA 原理失效；Stage 329 崩塌元凶是 `NC+τ→μ` 合成手术（归零 `logits13[:,1]` 立即反弹 `4.92×`）；Stage 336/337 “13 模型 4 家族集成”给 `AttnReg`/`ZeroMHA` 赋权 `0.0%`，且单独 4 种子 `E5-0B` 在 `r == 15` 6/8 指标反超，证实 Gen6 应转向单一统一强家族 + $M \ge 4$ 颗完全独立端到端种子。
3. **跨模拟版本（`dbbdb51 → 48a9e3d`）四项真实硬件迁移隐患已暴露**：无条件双重 SiPM 饱和（`9,102.5 PE`）、`FaserSD.cc:46` 零涂抹磁谱仪、`dbbdb51` `f_late > 2.5 ns` 径迹多重性伪影与 `16,489` 真实暗像素挤爆 `4096` 截断，必须在任何 Gen6 算法比较前作为 `Gen6-P0` 前置剥离修复。
4. **Gen6 全套设计、治理与接口文档闭环就绪**：70 组（95+ 篇）实时核验文献、12 项数学化提案、3 大非冗余核心引擎（`PinpointGen6UnifiedNet`）、`~254 GPU-h` 四阶受控实验计划、新 `Gen6-Holdout-Int (r == 12 \setminus \text{Tune2k})` 治理宪章及编码代理完整接口规范全部落盘，且全程保持 `seal_violations = 0`。

### 待实验检验的核心研究假设 `[假设 / Hypothesis]`

1. **工程提速与无偏缩放假设**：落地 `Gen6TrainEngine`（`O(1) EMA-FAMO` + GPU CSR + 8 档静态桶 `torch.compile` + `B=256`）可将训练吞吐提升 **`3.5×–6.0×`**（H100 MIG $\ge 850\text{ evt/s}$）；放开全量 `2.55M` 流式 + $K=5$ OOF 退火并按 IsoFLOP 扩展至 `18.5M–32.0M` 可消除 `-12.1%` 样本内挖掘偏差并显著拉升 `ScintOnly` 性能。
2. **粒子级关联与微顶点架构假设**：以 `MCS-HGPF-UOT` + `PID-CoMM` + `MaskNDIVE` + `TopoDecay-MIParT` 取代 `3×256d` 全局融合与离散前端，配合 `Brem-Molière-KalmanNet` 修复厚钨非高斯散射，有望系统缩小 `Front30` `24.42 pp` 鸿沟并将 `F30 W184 Charm AUROC` 推至 `>= 0.885`。
3. **零漂移尾部微调与混合预训练假设**：`Spectral-Tail-HydraLoRA + HT SOPA-pAUC + Unbinned-Profile-INFERNO-v2` 预期在主任务 `0.0000` 漂移下打破 Stage-2 `+0.00 pp` 死局并闭合未修正 `raw Gate 1/2`；`Phase-0C SuperJEPA + Pure-SSL (r==14)` 预期击败等算力 `16 ep` Scratch 对照并大幅收窄 `48a9e3d` Birks 偏移衰减；全流程收敛旗舰目标指向 `Full T@1% >= 24.5%`、`F30 T@1% >= 34.0%` 与 `Z0_sys,2t >= 1.30–1.55σ`（均属待证伪假设，当前为 **`未测量`**）。

---

## 下一步计划

按 [05_controlled_experimental_roadmap.md](../roadmap/gen6/05_controlled_experimental_roadmap.md) 立即启动 **Stage G6-0（`Gen6-P0` 清洁基线、真实物理压力测试与高吞吐编译底座，预计 `~14 GPU-h` / `1.5 天`）**，严禁跳过任何门禁直接进入算法对比：

1. **上游兼容补丁与升级 CSR 缓存重建**：
   - **具体任务**：按 [07_implementation_ready_technical_design.md](../roadmap/gen6/07_implementation_ready_technical_design.md) §1.1 向后兼容扩展 `fast_rdf_extractor.hpp`、`build_csr_cache_rdf.py`、`geometry_p0.py` 与 `_amp_dtype_for_device`（Provenance 单次饱和守卫、`>0.24 MIP` 暗噪安全排序、补导出 `pix_parent_tid` / `sig44_label`、磁谱仪 `0.1 mm` 去重与 `17/580 μm` SCT 涂抹、剔除 `f_late` 引入 Rényi 3rd-PE 时间、修复 T4 `including_emulation=False`）。
   - **所需输入**：官方 Bonn `MC 10085–10088` 非封存 `r <= 14` ROOT 文件与既有 `libfast_rdf_extractor.so`（HTCondor CPU 5-折并发生成 `r <= 14` `mmap_dir` 紧凑缓存，并将 `r == 12 \setminus \text{Tune2k}` 立即 `chmod 0o444` 封存）。
   - **验收标准**：`seal_violations == 0`；`pix_parent_tid` 与 `sig44_label` 非零覆盖率 100% 核验；EOS 新增总占用控制在 `~38 GB` 以内。
2. **搭建 `src/analysis/flavour/gen6/` 骨架与 5 套自动化防泄漏测试**：
   - **具体任务**：实现 `Gen6Config`、`Gen6SealAuditGuard`、`DifferentiablePinpointDigitizer + StressGen6-Realistic`、`Gen6MmapCSRDataset`（GPU CSR 散射 + 8 档静态桶 `torch.compile`）、`PrimaryFlooredEMAFAMO` 与修复 6 项代码 Bug 的清洁主干（全 `54` 站 `e2_interm`、真 3D `pmu_xyz`、`MaskedRMSNorm2D`、移除死头 `sally_head`）。
   - **验收标准**：5 套单元测试 `tests/test_gen6_{unit_and_shapes,truth_leakage,masking_leakage,numerical_stability,statistical_contracts}.py` **100% PASS**（`Gate-A == 0.0`、`i.i.d. <= 1e-5`、`test_mask_invariance == 0.0`、`oof_overlap == 0`、`Overfit-64` 损失 `< 0.05`）。
3. **双锚点基线标定与等算力对照落盘**：
   - **具体任务**：在 `StressGen6-Realistic` 上对旧冻结 `E5-0B` 做一次只读体检（`G6-Ref-Legacy`）；在统一 NVIDIA H100/A100 `bf16` + 几何 `fp64` 上以 $M = 4$ 颗完全独立种子运行 `G6-P0-Scratch`（`8 ep` 与 `16 ep` 等算力双档）及独立 4 种子原 Phase-0B `G6-P0-0B`，实测并记录精确单事例 GFLOPs、峰值 VRAM 与单步吞吐。
   - **验收标准**：H100 MIG 端到端训练吞吐 $\ge 3.5\times$ `E5-0B`（$\ge 850\text{ evt/s}$）；`Dark-Safe >0.24 MIP` 在真实 `16,489` 暗噪下 `F30 T@1%` 衰减 `< 1.5 pp`；全部达标后方可签发 `Gate G6-0 PASS` 并解锁 Stage G6-1 8 项单因子正交 Pilot。
