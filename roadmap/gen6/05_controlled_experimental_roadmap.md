# Pinpoint-Gen6 受控实验路线图、算力编排与数据治理宪章

- **文档定位**：Pinpoint-Gen6 总体技术路线文档 **Deliverable 5**（受控实验路线图、因果对照规程、量化验收门禁、双平台算力规划与数据治理宪章）。
- **关联文档**：
  - 现状与瓶颈审计：[01_current_architecture_and_bottleneck_audit.md](./01_current_architecture_and_bottleneck_audit.md)
  - 领域文献综述：[02_comprehensive_literature_review.md](./02_comprehensive_literature_review.md)
  - 12 项候选研究提案：[03_candidate_research_proposals.md](./03_candidate_research_proposals.md)
  - 统一 Gen6 架构设计：[04_proposed_gen6_architecture.md](./04_proposed_gen6_architecture.md)
  - 优先级评估与发表战略：[06_prioritisation_and_publication_strategy.md](./06_prioritisation_and_publication_strategy.md)
  - 可直接实施工程规范：[07_implementation_ready_technical_design.md](./07_implementation_ready_technical_design.md)
- **基线日期与合规声明**：2026-12-02；纯规划与治理文档，未提交任何训练或 HTCondor 作业，对所有封存数据集（`Cal-A` / `Cut-B` / `Confirm` / `r >= 16` 及原始 `r == 15` 预测文件）保持零读取（`r == 15` 历史数值仅引自 Stage 337 既定归档摘要）。
- **认识论标注契约**：文中一切历史指标、硬件吞吐、源码位置与数据集计数均标注 **`[Fact]`**；所有面向 Gen6 的预期增益、墙钟估算与缩放预测均标注 **`[Hypothesis]`**；未测量项严格注明 **`未测量`**。

---

## 1. 总体分阶受控实验阶梯（Stage G6-0 $\to$ G6-1 $\to$ G6-2 $\to$ G6-3）

### 1.1 设计原则：单一强模型家族的严格正交因果演进

基于 Stage 336/337 实证（详见 [01_current_architecture_and_bottleneck_audit.md](./01_current_architecture_and_bottleneck_audit.md) §6）**`[Fact]`**：所谓“13 模型 4 家族集成”中 `AttnReg`（2 种子）与 `ZeroMHA`（2 种子）被 `RegimeSimplexBlenderPhase5` 在全部 4 个观测域严格赋权 `0.0%`（浪费 `~76.5 GPU-h`），且单独 4 种子 `E5-0B` 在 `r == 15` 上于 6/8 项核心指标反超 13 模型混合（`Full T@0.1%: 9.35% vs 9.05%`，`F30 T@0.1%: 16.09% vs 15.59%`，`BA4: 57.79% vs 57.67%`）。因此，Gen6 放弃低性价比的多异构家族堆叠，全面转向**单一统一强主干家族 `PinpointGen6UnifiedNet`**（定义见 [04_proposed_gen6_architecture.md](./04_proposed_gen6_architecture.md)）的**模块化正交因果演进 + $M = 4$ 颗完全独立端到端初始化种子**。

全部实验严格划分为四个顺序门控阶段（**任一阶段未通过硬门禁绝不进入下一阶段**）：

![Controlled Experimental Roadmap and 3x4 IsoFLOP Scaling Plan](figures/fig4_controlled_experimental_roadmap_and_scaling.png)

```mermaid
flowchart TD
    S0["Stage G6-0: Gen6-P0 Clean Baseline & Speedup Engine\nFix 6 Code/Physics Bugs + pix_parent_tid CSR + StressGen6-Realistic\n4x GPU Pipeline (O(1) FAMO, No Sync, GPU CSR, Compile) | ~14 GPU-h"]
    G0{"Gate G6-0\nThroughput >= 3.5x | Gate-A == 0.0\ni.i.d. <= 1e-5 | Mask-Leak == 0.0 | Overfit-64 PASS"}

    subgraph S1["Stage G6-1: Isolated Single-Factor Pilots on Fixed 800k (M=3 Indep. Seeds, 6-22 GPU-h/pilot, ~99 GPU-h total)"]
        P1A["Pilot-1 [D-1]\nOrthoPLE + FAMO\nMuon/LLRD + WSD-SAM"]
        P1B["Pilot-2 [D-2 + P6-Tail]\nSpectral-Tail-HydraLoRA\nSOPA-pAUC + Unbinned INFERNO-v2"]
        P1C["Pilot-3 [P2]\nMCS-UOT & PID-CoMM\nIso-Param 7.8M (B0..B4)"]
        P1D["Pilot-4 [C-1 / C-2 / B5-1]\n4a: Dark-PTv3 + MaskNDIVE + HGPflow\n4b: Brem-KalmanNet | 4c: TopoDecay"]
        P1E["Pilot-5 [P1]\nSuperJEPA + Pure-SSL r=14\n+ Gram Anchor vs 16-ep Scratch"]
        P1F["Pilot-6 [P3]\nM3-VarJEPA Surprise\n+ Front30->ScintOnly LUPI"]
        P1G["Pilot-7 [P5]\nClean FastMTT vs Point MLP\nvs 5D TauShell-FMPE + Guard"]
        P1H["Pilot-8 [B5-2 + P6-Digit]\nTransport-Hydra + Cl(1,3)-GATr\n+ DiffDigit Asymmetric Birks"]
    end

    G1{"Gate G6-1 (Per Pilot)\nPaired McNemar p < 0.01 or DeLong p < 0.01\nZero Non-Tau cond_BA3 / Pull / ECE Regression\nPass Matched-Compute / Iso-Param Control"}

    S2["Stage G6-2: Causal Composition & 3x4 IsoFLOP Scaling\nAdditive Composition into PinpointGen6UnifiedNet\nN in {8M, 18.5M, 32M} x D in {400k-OOF, 800k-OOF, 1.6M-OOF, 2.55M-Full + Pure-SSL}\nFlagship M=4 Truly Independent End-to-End Seeds | ~125 GPU-h"]
    G2{"Gate G6-2 (Dev-Val r=11 Pre-Freeze)\nAdditive Gain > 0 at Each Step | Raw Gate 1 <= 0.05 & Raw Gate 2 < 1.30\nIndep-Seed Gate 4 2t CV < 4.5% | 9/9 PV Pulls | Wilks & Hermans PASS"}

    S3["Stage G6-3: 48a9e3d Robustness Closure & One-Shot Gen6-Holdout-Int (r=12)\nStressGen6-Realistic (16,489 PixDark, Asym Birks, 17/580um SCT, Renyi Time)\nv6_clean_v3 Cross-Sim Audit -> Git+SHA-256 Freeze -> Single Unlock r=12 (250k) | ~16 GPU-h"]
    SEAL["PERMANENT SEAL INTACT\nCal-A (r=16..17) & Cut-B (r=18..19) = 0 Access\nr=15 Permanently Retired"]

    S0 --> G0
    G0 -->|PASS| S1
    G0 -->|FAIL: Debug & Fix| S0
    S1 --> G1
    G1 -->|KEEP Winners Only| S2
    G1 -->|KILL Non-Performing Branches| S2
    S2 --> G2
    G2 -->|PASS & Freeze SHA-256| S3
    G2 -->|FAIL: Calibrate/Prune on r<=11| S2
    S3 --> SEAL
```

### 1.2 各阶段精确执行内容与因果解耦设计

#### Stage G6-0：`Gen6-P0` 清洁基线、真实物理压力测试与高吞吐编译底座（强制前置）
在验证任何新算法前，将 [01_current_architecture_and_bottleneck_audit.md](./01_current_architecture_and_bottleneck_audit.md) 暴露的 **6 项确定性源码/物理缺陷** 与 **GPU 饥饿瓶颈** 单独剥离并修复（接口细节见 [07_implementation_ready_technical_design.md](./07_implementation_ready_technical_design.md)），防止将“修 Bug 收益”混充为“新模型创新”：

1. **清洁化数据与物理前端（`Gen6-P0 Data/Physics`）**：
   - 补齐 `pix_parent_tid (int32)`、`pix_parent_pdg (int16)`、`sig44_label (uint8)`（Sophon-44 细粒度物理反应/重味衰变谱）与 `mc_provenance_id (uint8)` 导出至非封存 CSR 缓存（`r <= 14`），并按 `r_mod20 in 0..9` 构建 10 分片（5 模折 `{0,1}..{8,9}`）零拷贝 `--format mmap_dir` 流式 `2.55M` 缓存与 `Pure-SSL (r == 14)` 纯观测零真值 `mmap_dir` 缓存；
   - 在 `fast_rdf_extractor.hpp:1027` 与 `observables_frontend.py:332` 增加 MC Provenance 开关，根除 `48a9e3d` 无条件双重饱和 Bug（`9,102.5 PE` 压顶）；
   - 强制开启真实 FASER SCT 涂抹（$\sigma_x = 0.58\,\text{mm}, \sigma_y = 0.017\,\text{mm}$）与 `0.1 mm` 去重（`geometry_p0.py:99-100`）；
   - 剔除 `calorimeter_desat.py:691` 受 `dbbdb51` 径迹多重性 $2.1/M\text{ ns}$ 污染的 `f_late > 2.5 ns` 通道，输入端引入 Rényi 第 3 光电子物理时间重合成；
   - 硅前端引入零真值暗噪安全排序键 `edep > 0.24 MIP || n_pix >= 2` 优先入窗，拆解 `48a9e3d` `PixDark=1e-5`（`16,489` 暗像素中 `~8,200` 过阈暗点）挤爆 `4096/2048` 截断灾难。
2. **代码缺陷修复与高吞吐引擎（`Gen6-P0 Engine`）**：
   - 修复 `expert_e2_interm` `st_h[:, :18, :]` 截断为全 54 站（覆盖全部 6 个中游硅站 `12, 19, 26, 33, 40, 47`）；修复 `calorimeter_desat.py:1293` 读取真实 `"spec_feat"` 恢复非零 $(p_{\mu,x}, p_{\mu,y})$；修复 `PreLNResGate2D` 空体素 `GroupNorm` 偏置渗漏；裁剪零使用的 `sally_head`（`68,115` 参数）与 23 列死零填充；
   - 落地 `Gen6TrainEngine`（`P4 + D-1`）五支柱吞吐栈：消除 10-pass/双反传 `PerBranchEMAGradCapper` 改单反传 `O(1)` 缓存缩放、清零全部训练/推理期 `.item()/.any()` 同步、消除 `3×` 重复 `pairwise_skew_dca_fp64`、修复 T4 `including_emulation=False`、启用 GPU 端 CSR 散射 + `pin_memory=True` + 8-bucket 静态形状 `torch.compile(mode="reduce-overhead")` + `B = 256`。
3. **诚实基准双锚点建立（Reality-Check + Clean Anchor）**：
   - **锚点 `G6-Ref-Legacy`**：把冻结的 Gen5 `E5-0B` 置于全新 **`StressGen6-Realistic`**（真实 `16,489` 泊松暗像素、`17/580 μm` SCT、Rényi 时间、非对称 $e/h$ Birks）下做一次零重训体检，如实记录旧模型真实抗扰基线；
   - **锚点 `G6-P0`（`~7.65M`, `train800k`, `M = 4` 独立端到端种子, H100 `bf16` + 几何 `fp64`）**：验证端到端训练提速 $\ge 3.5\times$、单步吞吐 $\ge 850\text{ evt/s}$、实测精确单事例 GFLOPs，并分别测出无预训练 **`G6-P0-Scratch`（`8 ep` 与 `16 ep` 等算力）** 及独立 4 种子原 Phase-0B **`G6-P0-0B`** 基准表。

#### Stage G6-1：低成本单因子正交 Pilot 验证（每分支严格仅测试 1 项核心创新）
为根除 Gen5 阶段的多因素捆绑（如 Stage 333 `D3+D4+D5` 捆绑、Stage 334 `80k→200k` 先验与算法混杂），Stage G6-1 固定在 `train800k`（统一 `Gen6-P0` 清洁输入、统一 NVIDIA Ampere/Hopper `bf16` + 几何 `fp64`、**$M = 3$ 颗真正独立预训练+微调种子**）上运行 **8 个相互正交的轻量化 Pilot**，覆盖 [03_candidate_research_proposals.md](./03_candidate_research_proposals.md) 的全部 12 项候选提案：

| Pilot 编号 | 对应提案与分支 | 唯一变更变量（相对 `G6-P0`） | 强制内部对照与单因子消融 | 单种子 / 总预算 (`M=3`) |
| :---: | :--- | :--- | :--- | :---: |
| **Pilot-1** | **D-1** (`OrthoPLE-FAMO-WSD`) | 训练器与顶层任务路由（零数据/零底层改动） | ① `O(1)` 固定缩放 vs `PrimaryFlooredEMAFAMO` vs 瓶颈 `Feature-FairGrad`；② `4-Regime MoE` vs `ObservableFiLM-TaskPLE`（等参）；③ `AdamW+Cos` vs `Muon(2D)+AdamW(LLRD=0.85)+WSD` vs `+15% Physics-SAM` | `1.5 h` / `~12 GPU-h` |
| **Pilot-2** | **D-2 + P6-Tail** (`Gen6TailProfileStage2`) | 仅替换 Stage-2 尾部适配与推断优化（挂载于冻结 `G6-P0` Stage-1 检查点） | ① Stage-1 `Head-A`；② 原冻结 `StratumRoutedNPHeadV3`；③ 无谱约束 LoRA vs 谱约束 `Tail-HydraLoRA(r=16, \|\|\Delta W\|\|_2\le 0.25)` + HT `SOPA-pAUC`；④ `+\mathcal{R}_{\text{Martingale-Tail}}$；⑤ `+Unbinned-Profile-INFERNO-v2`（仅率误差 vs 含形状 `JVP`/配对切向） | **`0.75 h`** / **`~6 GPU-h`** |
| **Pilot-3** | **P2** (`MCS-UOT & PID-CoMM`) | 仅替换 `GatedResidualMultimodalFusion` 与全局 `InfoNCE`（严格等参 `~7.8M`） | 5 阶逐级消融：`B0`（全局融合）$\to$ `B1`（仅 `PID-CoMM` `[S\|\|U]`）$\to$ `B2`（无锥偏置 `124`-token 注意力）$\to$ `B3`（+Highland MCS 锥偏置）$\to$ `B4`（+5 步 log-domain 非平衡 Sinkhorn UOT） | `1.8 h` / `~14 GPU-h` |
| **Pilot-4** | **C-1 + C-2 + B5-1**（硅与粒子层级三子开关） | 拆为 3 组独立子实验（先等参 `~7.8M`，再放开 `18.5M`） | **`4a (C-1)`**：`Coincidence-Gated PTv3` + `MaskFormer` + `FP64 NDIVE-Billoir`（含 1p-Kink 槽）+ `HGPflow`（`0` 暗噪 & 真实 `8,200` 暗噪双测）；**`4b (B5-1)`**：`Brem-Molière-KalmanNet` (`0.65M`) vs 等参高斯因子图 vs 无切向锥 GRU；**`4c (C-2)`**：`pix_parent_tid` 真值修复 vs `+CleanFastMTT-v2/3D NOMAD` vs `+MIParT + Ultrametric True-LCAG + 7-node Topographs` vs `+抗淹没正交池化 [z_iso\|\|z_bulk\|\|z_kin]` | `1.5–2.2 h` / `~22 GPU-h` |
| **Pilot-5** | **P1** (`Phase-0C SuperJEPA`) | 仅替换 Phase-0B 预训练与微调锚定（同 `G6-P0` 主干） | **强制等算力硬对照**：① `16 ep` WSD Scratch（等总曝光）vs 原 `Phase-0B`；② `+Sophon-44`；③ `+Zero-Leakage SuperJEPA + 分域 SIGReg + Tobit + Sonata`（仍在 `800k` 内）；④ `+Pure-SSL (r==14, 252k)`；⑤ `+DINOv3 Gram` 锚定 vs `LLRD=0.85` | `2.6 h` / `~16 GPU-h` |
| **Pilot-6** | **P3** (`M3-VarJEPA & LUPI`) | 挂载 `385k` 变分世界模型与 `Front30 -> ScintOnly` 特权蒸馏 | ① 确定性 `MMoE` 潜预测 vs 变分异方差 `M3-VarJEPA (CSD/ELBO)`；② 单独开关 `8D` $\mathcal{H}_{\text{null}}$ Physical Surprise 注入；③ 全局蒸馏 vs 前景能量掩码相对站对齐 `Si+Cal -> Cal-Only` LUPI（含 `r==14` 8,630 含硅事例） | `1.8 h` / `~9 GPU-h` |
| **Pilot-7** | **P5** (`TauShell-FMPE`) | 替换 `FastMTT_4d` 并升级下游 `CARL` 校准护栏 | ① 原 `FastMTT_4d`；② 纯解析修复 `CleanFastMTT-v2`（多体+去双计数+非对称 Jacobian，0 参数）；③ 等参 `421k` 确定性点回归 MLP；④ `5D OT-CFM` `TauShell-FMPE` + 潜流支撑度/逐箱 $N_{\text{eff}}$ 校准器 | `1.6 h` / `~8 GPU-h` |
| **Pilot-8** | **B5-2 + P6-Digit** (`Transport-Hydra + Cl(1,3)-GATr + DiffDigit`) | 纵深物质预算 SSM 主干 + 光锥 `FP32` 几何代数头 + 可微非对称 Birks 响应 | ① 普通双向 `Hydra` vs $\Delta z$ `Hydra` vs $(\Delta X/X_0, \Delta L/\lambda_I)$ `Transport-Hydra`（加时间剥离盲测）；② 非等变 Transformer vs 纯洛伦兹 vs 可控破缺 `Plücker-Cl(1,3)-GATr`（扫描 `25%/50%/100%` `Front30` 少样本曲线）；③ 有/无 `DifferentiablePinpointDigitizer` 非对称 $e/h$ Birks 随机化 | `1.9 h` / `~12 GPU-h` |

#### Stage G6-2：优胜模块因果组合、$3 \times 4$ 二维 IsoFLOP 缩放与全量 `2.55M` 旗舰定型
1. **单家族累加因果组合（Additive Composition Check）**：仅保留在 Stage G6-1 严格通过 Go 门禁的模块，按物理层级顺序逐块装入单一主干 `PinpointGen6UnifiedNet`，每一步均检验配对 McNemar / DeLong 增益为正且无多模块负干涉：
   - `Step C0`：`Gen6-P0 + Win(Pilot-1 D-1)`（高速低方差 `Gen6TrainEngine` 底座）；
   - `Step C1`：`+ Win(Pilot-3 P2 / Pilot-4 C-1, C-2, B5-1 / Pilot-8 B5-2 优胜组件)`（按 [04_proposed_gen6_architecture.md](./04_proposed_gen6_architecture.md) 收敛为统一 `MCS-HGPF-UOT` 能量守恒粒子关联层 + 微顶点/衰变层级，拒绝叠床架屋）；
   - `Step C2`：`+ Win(Pilot-5 P1 / Pilot-6 P3)`（引入 `Pure-SSL r == 14` 混合预训练与 `ScintOnly` 特权蒸馏）；
   - `Step C3`：`+ Win(Pilot-2 D-2 / Pilot-7 P5 / Pilot-8 DiffDigit)`（挂接零漂移 `Gen6TailProfileStage2` + `DifferentiablePinpointDigitizer` + 校准护栏）。
2. **Pass-1 挖掘偏差三方统计对照（`1.6M` 规模）**：直接对照 `In-Sample Pass-1` vs **`K=5` Chunk-Modulo OOF Pass-1** vs **`2.55M` Zero-Weight WSD Streaming**，定量验证消除 [01_current_architecture_and_bottleneck_audit.md](./01_current_architecture_and_bottleneck_audit.md) §6 实证的 `-12.1%` 样本内 Top-5% 背景枯竭偏差对 `Gate 1` 校准斜率与 `0.1% FPR` 效率的净改进。
3. **受控 $3 \times 4$ 二维 IsoFLOP 缩放扫描（固定单一优胜架构）**：
   - **参数档**：`Gen6-S (~8.0M)`、`Gen6-M (~18.5M)`、`Gen6-L (~32.0M, 稀疏 Top-2 激活 ~24.5M)`；
   - **数据池**：`400k-OOF`、`800k-OOF`、`1.6M-OOF`、`2.55M-Full Zero-Weight WSD (+ 252k Pure-SSL)`；
   - 拟合分域双曲面缩放方程 $L_{\text{tail}}^{(r)}(N_r, D_{\text{eff}}^{(r)}) = E_r^{\text{phys}} + A_r N_r^{-\alpha_r} + B_r (D_{\text{eff}}^{(r)})^{-\beta_r}$，定量锁定最优计算分配点与物理饱和渐近线 $E_r^{\text{phys}}$。
4. **旗舰定型（$M = 4$ 真正独立端到端种子）**：以 4 颗互不共享任何预训练权重的随机种子（`seeds = {101, 102, 103, 104}`）在统一 NVIDIA H100/A100 `bf16` + 几何 `fp64` 上完成全流程训练；对比单种子均值、同源 `Greedy Model Soup` 与 4 种子独立集成，在 `Gen6-Val-Dev (r == 11)` 上验证全部统计门禁后进入 Stage G6-3。

#### Stage G6-3：`48a9e3d` 真实系统误差闭合与 `Gen6-Holdout-Int (r == 12)` 一次性盲测
1. **跨模拟版本与严酷硬件鲁棒性终审**：在 `StressGen6-Realistic`（全量 `16,489` 暗像素截断竞争、非对称 $e/h$ Birks、Rényi 时间、`17/580 μm` SCT 涂抹、`PixEff -5%`、`E-scale ±5%`）及非封存 `v6_clean_v3`（含 `48a9e3d` 5 组配对探测器系统误差分片与 `W184-EPPS21 NC Charm`）上无重训检验零崩溃迁移。
2. **冻结清单与单次盲测**：所有后处理参数（`Bag5ResMLPCARL` + 逐箱 $N_{\text{eff}}$ 护栏 + 二次变形回归器 + 锁定 `Tong NP / CRC` 切点 + `EB PV Pulls` + 温度缩放 $T$）严格仅在 `Gen6-Screen (r == 10)` 拟合冻结；在干净 Git 工作树提交 `roadmap/gen6/gen6_pre_holdout_freeze_manifest.json`（含 40 位 Git commit SHA、全模型权重与校准器 SHA-256）；经人类明确授权后，对洁净未触碰的 **`Gen6-Holdout-Int (r == 12 \setminus \text{Tune2k}, 250,000 事例)`** 执行**唯一一次**前向推理与全套预注册验收。**`Cal-A (r=16..17)` 与 `Cut-B (r=18..19)` 全程零接触、永久保持封存。**

---

## 2. 严格实验对照规程（根除全部 Gen5 历史混杂源）

| 对照纪律 | Gen5 历史混杂教训（`01` 审计 `[Fact]`） | Gen6 强制执行硬规程 |
| :--- | :--- | :--- |
| **1. 等算力与等曝光对照** | `E5-0B` 获 `8.8–9.6M` 总曝光，而 `E5-Unified-SWA` 仅 `6.4M`，缺 `12–14 ep` 从头对照 | 任何预训练方案（`SuperJEPA` / `Phase-0B` / `VarJEPA`）**必须**配对同等总曝光量与同等墙钟 GPU-h 的 WSD 从头训练对照 |
| **2. 等参数与结构归因剥离** | `EC-1..6` 参数从 `1.14M` 跨至 `9.01M`、`bs` 从 `64` 至 `512`；`E2-G → EC-1` 三改动捆绑 | 所有新架构 Pilot（P2, C-1, C-2, B5-2）**先交 `7.8M ± 0.15M` 严格等参对照**，通过后再在 G6-2 放开至 `18.5M / 32M` |
| **3. 独立初始化种子铁律** | `e5_0b_800k_s42..44` 复用同一颗 `400k` 预训练主干，伪造 `±0.07%` 低方差并低估 `Gate 4` | Pilot 至少 $M = 3$ 颗、旗舰与 `Gate 4` 必须 **$M = 4$ 颗从预训练第一步起 100% 独立**的随机种子；manifest 强制记录各预训练主干独立 SHA-256 并断言两两不等 |
| **4. 统一数值精度与硬件一致性** | `E5-0B` 将 3 颗 MI100 `fp16` 种子与 1 颗 H100 `bf16` 种子混算均值/方差 | 同一实验矩阵及同一家族进入 `Gate 4` 的全部种子**强制统一 `torch.bfloat16`（NVIDIA Ampere/Hopper+）+ `IEEE-FP64` 几何核**；MI100 `fp16` 仅跑独立并行消融分支 |
| **5. 严格零泄漏自动化门禁** | 历史 `FaserSD` 零涂抹、`dbbdb51` `f_late` 伪影、Stage 328/329 掩码捷径风险 | 每次训练前后自动运行 [07_implementation_ready_technical_design.md](./07_implementation_ready_technical_design.md) 5 大测试套件：① `Gate-A (atol = 0.0)`；② 单事例 `i.i.d. (<= 1e-5)`；③ `test_mask_invariance (atol = 0.0)`；④ 数值稳定性（`bf16/fp64` 零 NaN）；⑤ `Gen6SealAuditGuard` 违禁访问计数 `== 0` |
| **6. 统一配对统计显著性报告** | 部分 Stage 334 消融为单种子 `n=1`；Stage 336 缺同种子配对 SWA 对照 | 全部主比较必须在 `Gen6-Val-Dev (252,653 事例, 146 chunks)` 上输出：**配对精确 McNemar 检验**（`1% / 0.1% FPR`）、**配对 DeLong 检验**（`Global / Front30 W184 Charm AUROC`）与 **`chunk_id` 整群块自助法（`B = 2,000`）95% CI** |

---

## 3. 四维评估指标体系与逐阶 Go / Pivot / Kill 量化门禁

### 3.1 完整四维强制记分卡（所有实验脚本统一输出 JSON Schema）

1. **Primary Physics Metrics（核心物理目标）**：
   - `Full-Target` 与 `Front30_obs` 切片内精确 `1.0% FPR` 与 `0.1% FPR` 下 $\nu_\tau$ 效率（附二项 95% CI 与整数 `TP/N_tau, FP/N_bg` 计数）；
   - `Full-Target` 与 `Front30_obs` `Tau vs W184 Charm AUROC`（配对 DeLong SE）；
   - **分 $\tau$ 衰变道效率（`1% / 0.1% FPR`）**：$\tau \to e\nu\bar{\nu}$ (`label_7 == 3`)、$\tau \to \mu\nu\bar{\nu}$ (`label_7 == 4`)、$\tau \to \text{had}+\nu_\tau$ (`label_7 == 5`，细分 1-prong 与 3-prong)；
   - **分 5 类背景拒斥倍数（固定 `20%` 与 `10%` 信号效率下的 $1/\text{FPR}_c$）**：`eCC_light`、`eCC_charm`、`muCC_light`、`muCC_charm`、`NC`；
   - **冻结工作点实测 FPR**：`Gen6-Screen` 锁定的 `Tong NP (δ = 0.05)` 与 `Conformal CRC` 在 `α ∈ {10%, 5%, 1%, 0.1%}` 下的实测背景通过率及 95% 置信上界；
   - **2 吨 HL-LHC 物理发现显著度与信号强度精度**：主口径 `mc8588_exact`（$S_\tau = 40.0, B_{\text{tot}} = 13,300.0$）与副敏感度口径 `stage330_fiducial` 的 $Z_{0,\text{sys}}^{2\text{t}}$、$\sigma_\mu^{\text{profile}}$ 及相对 4 子箱分箱法的增益倍数（`MC_YIELD` 仅作辅助数值诊断，严禁与物理 2t 混标）。
2. **Auxiliary & Multi-Task Physics Metrics（硬红线：非 $\tau$ 味精度严禁退化）**：
   - `Full-Target` & `Front30_obs` `BA4`、`NLL`（原始 + 温度校准）、`15-bin ECE`、`Brier Score`；
   - **非 $\tau$ 条件三分类 `cond_BA3 (e / μ / NC)`** 与 OvR AUC（保护通用中微子物理分析，硬要求相对 `Gen6-P0` $\Delta\text{cond\_BA3} \ge -0.10\text{ pp}$）；
   - 顶点重建：`Front30` & `ScintOnly` `PV XY / |ΔZ|` 中位误差 [mm]、**`9/9` 分域三轴 Student-$t(\nu=3)$ Pulls 落在 `[0.85, 1.15]`**、`SV` 3D 位移与飞行长度 $L_{3\text{D}}$ 残差；
   - 能量/动量与微观重建：去饱和总能量 & $p_T^{\text{had}}$ MAE [GeV]、硅径迹 3-hit 同 `trackID` 纯度/召回率、`True-LCAG` 7 类 Macro-F1 与**超度量非法树环路违背率**；
   - **分 4 观测体制明细表**：`Front30_obs`、`Interm150_obs`、`ScintOnly_obs`、`InBore-Muon_obs` 独立指标。
3. **Robustness & Statistical Closure Metrics（稳健性与严格无分箱闭合）**：
   - **跨种子/跨独立预训练稳健性**：`M = 4` 完全独立种子间 `T@1%/0.1%` 标准差与 `Gate 4 2t CV`（严格要求 `< 5.0%`，目标 `< 3.5%`）；
   - **`StressGen6-Realistic` 硬件与模拟偏移矩阵**：真实 `16,489` 暗像素 `PixDark = 1e-5`（`false_front30_rate` 与 `F30 BA4/T@1%` 跌落）、`PixEff -5%`、非对称 $e/h$ Birks、`E-scale ±5%`、时间剥离 / Rényi 重合成偏移、真实 `17/580 μm` SCT 涂抹与 `v6_clean_v3` 跨版本迁移；
   - **分能区与运动学平稳性**：按 $E_\nu \in [<300, 300\text{–}800, >800]\text{ GeV}$ 与非弹性度 $y \in [<0.4, 0.4\text{–}0.7, >0.7]$ 分箱检视 `T@1%` 与假阳性平坦度；
   - **升级版 ATLAS 5-Gate 严格闭合**：**未修正 `raw Gate 1`**（5 类斜率误差 `<= 0.05` 且 $\max_c |\mathbb{E}[e^{g_c}] - 1| \le 0.03$）、**未修正 `raw Gate 2 < 1.30`**（同步报告逐箱 $N_{\text{eff,bin}} \ge 25$ 与有限样本伴随值）、`Gate 3`（5 项系统误差二次形变闭合全部 `< 1.30`）、`Gate 4`、`Gate 5`（Unbinned/Binned $\ge 4.0\times$）、`Wilks (2,000 toys, KS p > 0.05, 100% converged)`、`Hermans SBC (1,000 draws, max_err <= 0.030)`。
4. **Compute & Engineering Efficiency Metrics（强制实测，补齐 Gen5 `未测量` 缺口）**：
   - 总参数量与激活参数量 [M]；单事例前向 & 训练 **GFLOPs**（以 `torch.profiler` / `fvcore` 在 `B=1` 与 `B=256` 实测）；峰值 VRAM [GB]；单 epoch 墙钟时间与吞吐 [evt/s]；单种子全流程 GPU-h；单事例推理延迟 [ms/evt, `B=1` & `B=256`]。

### 3.2 逐阶段与逐 Pilot 量化 Go / Pivot / Kill 决策门禁表

| 阶段 / Pilot | **Go（通过并晋级）量化门槛** | **Pivot（调优复测）条件** | **Kill（坚决淘汰）判据** |
| :--- | :--- | :--- | :--- |
| **Stage G6-0** (`Gen6-P0`) | 吞吐 $\ge 3.5\times$ `E5-0B`（H100 MIG $\ge 850\text{ evt/s}$）；`Gate-A == 0.0`, `i.i.d. <= 1e-5`, `Overfit-64` 损失 `< 0.05`；`e2_interm` 全 54 站 & `pix_parent_tid` & `17/580 μm` SCT 单测 100% 通过；`Dark-Safe >0.24 MIP` 在真实 `16,489` 暗噪下 `F30 T@1%` 衰减 `< 1.5 pp` | 吞吐 `2.5–3.5×`（排查 `torch.compile` graph break 或剩余同步点） | 不允许跳过，必须修至全绿 |
| **Pilot-1** (`D-1` `OrthoPLE-FAMO-WSD`) | 吞吐较 `GradCapper` $\ge 1.8\times$ 且同 `800k` 下 `Full T@1% >= +0.5 pp`（$p < 0.01$）且 `cond_BA3` 退化 $\le 0.10\text{ pp}$、独立 3-seed `Gate 4 CV < 4.5%` | 加速达标但精度持平（`[-0.2, +0.5] pp`）：保留 `O(1) FAMO + WSD` 底座，单独验证是否裁剪 `PLE` 或 `Muon` | 若 `Full T@1%` 掉 $> 0.3\text{ pp}$ 或 `ECE > 0.005` 或破坏 `9/9 Pulls` |
| **Pilot-2** (`D-2 + P6-Tail`) | **主任务漂移严格为 `0.0000`**；相对冻结 Stage-1 `Head-A` 取得 `Full T@0.1% >= +0.8 pp` 或 `Z0_sys,2t >= +8%`（McNemar $p < 10^{-4}$）；且 **`raw Gate 1 <= 0.05` 与 `raw Gate 2 < 1.30`** | `T@0.1%` 提升 `+0.4~0.8 pp` 或 `raw Gate 2 ∈ [1.30, 1.50]`：调紧 `g_max_cap ∈ [4.5, 5.0]` 与 `kappa_l` | 若相对 `Head-A` 净增益 `< +0.3 pp` 或 `raw Gate 2 > 1.60` 或推理开销 $> 20\%$ |
| **Pilot-3** (`P2` `MCS-UOT & PID-CoMM`) | 等参 `7.8M` 下 `F30 T@1% >= +2.0 pp`（$p < 0.01$）或 `F30 W184 AUROC >= +0.012`（DeLong $p < 0.01$），且 `Full T@0.1% >= +0.8 pp`，无 `ScintOnly` 退化 | 仅 `PID-CoMM` 或仅 `MCS-Cone` 有效而 UOT 持平：仅合入有效子模块 | 等参对比下 `F30 T@1% < +0.8 pp` 且 `W184 AUROC < +0.005` |
| **Pilot-4** (`C-1 / C-2 / B5-1`) | **`4a`**: `F30 T@1% >= +2.5 pp` 且 8,200 暗噪下退化 `< 1.5 pp`；**`4b`**: 1-prong $\tau$ vs `eCC` `T@1% >= +2.0 pp`；**`4c`**: `F30 W184 AUROC >= +0.015` 且高 $y>0.7$ `T@0.1% >= +10%` 相对增益 | 某子模块有效但耗时 $> 2\times$：优化 kernel 或只采纳高 ROI 子模块（如 `4b + 4c` 独立合入 `P2`） | `4a` 发生 `EC-3` 式匈牙利匹配坍缩或 `PV XY > 0.22 mm`；`4b/4c` 显著性 $p > 0.05$ |
| **Pilot-5** (`P1` `SuperJEPA + Pure-SSL`) | **必须击败等算力 `16 ep` WSD Scratch 对照**（`Full T@1% >= +0.8 pp`, $p < 10^{-4}$）且混入 `r==14` 带来正向增益（`A3 > A2`）+ `48a9e3d`/Birks 退化收窄 `>= 25%`；`test_mask_invariance == 0.0` | 击败原 `Phase-0B` 但未超 `16 ep` Scratch：保留 `Sophon-44 + Tobit + Gram` 锚定并调低掩码率 | 若落后于 `16 ep` Scratch 或 `Pure-SSL r==14` 带来负迁移（`A3 < A2 - 0.2 pp`） |
| **Pilot-6** (`P3` `VarSurprise-Distill`) | `ScintOnly T@1% >= +1.0 pp`（$p < 10^{-4}$）且 `ScintOnly PV XY` 改善 `>= 8%`（推理零增量）；或 `8D Surprise` 单独使 `Full T@0.1% >= +0.6 pp` | 仅 LUPI 有效而 `Surprise` 无贡献（或反之）：拆解保留有效一半 | `ScintOnly` 增益 `< +0.4 pp` 且 `PV` 无改善 |
| **Pilot-7** (`P5` `TauShell-FMPE`) | `FMPE` 必须击败 `F1` 解析修复版 `CleanFastMTT-v2` 与 `F2` 等参点回归 MLP（`F30/Full T@0.1% >= +0.6 pp`），且 5D 后验 `SBC KS p > 0.05`、生成护栏助 `raw Gate 2 < 1.30` | 若 `F1` 解析修复拿走绝大部分增益而 `FMPE` 边际 `< 0.5 pp`：主线保留 `F1` + 校准护栏，`FMPE` 留作专门的 $E_\nu$ 展开论文支线 | 出现 `EC-4` 式后验坍缩或推理延迟 $> 5\times$ |
| **Pilot-8** (`B5-2 + P6-Digit`) | `Transport-Hydra` 在 `ScintOnly/Interm150` `T@1% >= +1.2 pp` 且时间剥离跌落 `< 0.3 pp`；`Cl(1,3)-GATr` 在 `Front30 25%–50%` 少样本区显著胜出或全量 `tau_mu/3-prong T@0.1% >= +10%` 相对增益 | 若 `Transport-Hydra` 强而 `Cl(1,3)-GATr` 全量持平：单采 `Transport-Hydra` 替换量能器卷积主干 | 若 `bf16/fp32` 数值不稳或全面落后于 `Pilot-3/4` 主干 |
| **Stage G6-2**（组合 + 缩放 + 旗舰） | 单一旗舰家族（$M=4$ 独立种子）在 `Gen6-Val-Dev` 达标：**`Full T@1% >= 24.5%`**, **`Full T@0.1% >= 11.0%`**, **`F30 T@1% >= 34.0%`**, **`F30 W184 >= 0.885`**, **`Z0_sys,2t >= 1.30σ`**, `9/9 Pulls`, `raw Gate 1 <= 0.05`, `raw Gate 2 < 1.30`, 独立 `Gate 4 2t CV < 4.5%`, `Wilks & Hermans PASS` | 某个 `Gate` 边缘未过（如 `raw Gate 2 ∈ [1.30, 1.40]`）：仅在 `r <= 11` 上收紧校准护栏，严禁提前触碰 `r == 12` | 若全量 `2.55M + 18.5M/32M` 较 `800k` 净增 `< +1.5 pp`，立即检查 OOF/编译精度并重新评估物理饱和上限 |
| **Stage G6-3** (`Gen6-Holdout-Int r==12` 盲测) | 预注册全项验收：`seal_violations == 0`, `Gate-A == 0.0`; `Full T@1%` 相对 `Dev-Val` 衰减 `<= 0.8 pp`; `4/4` Tong NP 切点 `FPR <= α`; `5/5` ATLAS 原始门全通过; `StressGen6-Realistic` 下 `48a9e3d` 退化 `< 4.5 pp` | 若仅 `Gate 1/2` 出现新样本统计涨落：如实报告诊断结果，**严禁在 `r == 12` 上调参重跑**（如确需新迭代，必须将 `r == 12` 退役并转用备用盲测区 `r == 13 \setminus \text{Tune6k}`） | 任何盲测泄漏违约立即作废当次结果 |

---

## 4. 算力、存储与双平台基础设施执行规划（HTCondor + Kubeflow，纯规划零提交）

### 4.1 磁盘存储与 CSR 缓存重建成本核算

1. **EOS 存储空间（`/eos/home-x/xcheng/FASER/Pinpoint/results/gen6/`）**：实测 `/eos/home-x/xcheng` 所在池可用 **`1.6 PB`**（使用率 `62%`）**`[Fact]`**；遵循 `AGENTS.md` 精简原则及 [07_implementation_ready_technical_design.md](./07_implementation_ready_technical_design.md) §4.1 规范，采用 `build_csr_cache_rdf.py --format mmap_dir` 输出未压缩 `numpy.memmap` 分片目录（规避 `.npz` zip 归档不支持 `mmap_mode='r'` 及 zlib CPU 解压瓶颈），EOS 新增总占用控制在 **`~38 GB`** 以内 `[Hypothesis]`：
   - **全量 `Gen6-Train` `2.55M` 按 `r_mod20 in 0..9` 组织的 10 分片零拷贝 `mmap_dir`（`shards_r0..9_mmap/`）**：约 **`~32–34 GB`**（每分片 `~3.2–3.4 GB`，增补 `pix_parent_tid (int32)`、`pix_parent_pdg (int16)`、`sig44_label (uint8)` 与 `mc_provenance_id (uint8)` 并剔除冗余列；原生支持 $K=5$ 模折 `{0,1}..{8,9}` OOF 与全量流式读取，单进程峰值主机内存 RSS 严格 `< 3.5 GB`，远低于 `MIG 1g.12gb` 的 `14.5 GB` RAM 上限）；`train800k`（Stage G6-0/G6-1）通过紧凑索引清单直接零拷贝切片该 `mmap_dir`，无需额外磁盘副本；
   - **`Pure-SSL (r == 14)` 未压缩纯观测 `mmap_dir`（`pure_ssl_r14_mmap/`，`0` 真值列）**：`~2.0 GB`（与上述 10 分片构成 `10+1` 个统一 `numpy.memmap` 分片目录）；
   - **`Gen6-Holdout-Int (r == 12 \setminus \text{Tune2k}, 250k)` 只读封存 `mmap_dir`（`0o444`）**：`~2.0 GB`（仅在 Stage G6-0 生成并立即 `chmod -R 444`，由 `Gen6SealAuditGuard` 锁死）；
   - **CPU 预处理耗时**：依托现有 C++ `libfast_rdf_extractor.so` + Polars `0.18`（16–32 核多线程，规避 `LCG_108_cuda` 中 `pyarrow` 缺少 `zstd` 解码器的问题 **`[Fact]`**），生成全套 `r <= 14` 升级 `mmap_dir` 分片约需 **`1.2–1.6 墙钟小时`**（HTCondor CPU 5-折并发仅需 **`~25 分钟`**）`[Hypothesis]`。
2. **AFS Home 空间（`~/condor/Pinpoint/gen6/`）**：严格仅存放轻量化 `.sub` 与 `.sh` 提交脚本（总计 `< 5 MB`），全部作业日志、JSON、图表与模型权重写入 `/eos/home-x/xcheng/FASER/Pinpoint/results/gen6/`。

### 4.2 HTCondor 与 Kubeflow 双平台精确调度策略

- **HTCondor 提交策略（主力大规模并行，统一 `NVIDIA bfloat16`）**：
  - 提交前强制检查 CERN 全部可用 `schedd` 队列长度与空闲状态（如 `condor_status -schedd` 对比 `bigbird20.cern.ch` 等），选择最空闲且兼容 GPU 作业的 `schedd` 并记录选择依据；
  - 硬件选卡约束：`require_gpus = (((Capability =!= undefined && Capability >= 8.0) || regexp("H100", DeviceName)) && GlobalMemoryMb >= 10000)`（严格排除 V100 `sm_70`；`Gen6-L 32M` 与 `B=512` 作业限定 `GlobalMemoryMb >= 24000` 如 `H100 MIG 2g.24gb / 3g.47gb / H100 NVL / A100-40GB`）；
  - 作业申请 CPU 核数 `4–6` 核匹配 `OMP_NUM_THREADS=4` 与双缓冲 `pin_memory` 预取线程，启用 Stage-1 / WSD 稳态点原子落盘防抢占丢失。
- **Kubeflow 并行编排策略（`1 NVIDIA GPU + 2 AMD MI100 GPUs`）**：
  - **1× Kubeflow NVIDIA GPU（H100 NVL / A100 / Blackwell）**：专责低延迟交互式开发与关键路径串行任务——Stage G6-0 `torch.compile` 基准标定与单测、`Pilot-2 (D-2)`（`< 1 h`/run）、`Pilot-7 (P5)`、`Stage G6-3` 5 项系统误差扰动推理与 `2,000` Wilks + `1,000` Hermans SBC 闭合；
  - **2× Kubeflow AMD Instinct MI100（ROCm `fp16`）**：**严格执行硬件精度隔离红线——严禁将 MI100 `fp16` 种子与 NVIDIA `bf16` 种子混入同一家族的 `Gate 4` 方差统计。** 充分利用其免费并行算力执行自洽独立任务：① `Pure-SSL (r == 14)` 无监督 `RankMe` 与掩码率/SIGReg 超参初筛；② 独立验证 `Pilot-1/Pilot-6` 跨硬件精度一致性复核；③ `Dual Gate-A`（CPU `atol=0.0` + GPU `atol=1e-6`）与全量 `v6_clean_v3` 跨版本推理诊断。
  - 启动 Kubeflow 作业前若检测到用户凭据未登录，按 `AGENTS.md` 规范先行提醒用户登录。

### 4.3 全周期算力与显存总预算表（`[Hypothesis]` 基于 `4×` `Gen6TrainEngine` 加速栈估算）

| 阶段 | 核心任务清单 | 预估峰值 VRAM | 分配后端 | 预计 GPU-h（NVIDIA 等效） | 预计墙钟工期（并行） |
| :--- | :--- | :---: | :--- | ---: | :---: |
| **Stage G6-0** | 升级 CSR 缓存（CPU）+ `Gen6-P0` 4 独立种子（`8 ep` & `16 ep` Scratch + 原 Phase-0B）+ `StressGen6-Realistic` | `10–14 GB` | Kubeflow NV + HTCondor CPU/GPU | `~14 GPU-h` | `1.5 天` |
| **Stage G6-1** | 8 大单因子正交 Pilot（每 Pilot $M=3$ 独立种子 + 内部对照，固定 `800k`） | `11–18 GB` | HTCondor GPU 并行 + Kubeflow NV/MI100 | `~99 GPU-h` | `4–5 天` |
| **Stage G6-2** | 优胜模块逐块累加验证（`~22 h`）+ Pass-1 OOF 三方对照（`~15 h`）+ $3\times 4$ IsoFLOP 缩放扫描（`~52 h`）+ 旗舰 $M=4$ 独立端到端种子（`~36 h`） | `16–30 GB` | HTCondor H100/A100 主力并行 | `~125 GPU-h` | `5–6 天` |
| **Stage G6-3** | `StressGen6-Realistic` 全量扰动 + `v6_clean_v3` 诊断 + 5-syst 二次变形 + 2k Wilks/1k Hermans + **`r == 12` 一次性盲测** | `14–22 GB` | Kubeflow NV + 20-core CPU | `~16 GPU-h` | `1.5 天` |
| **全计划合计** | **完整 Gen6 研发、缩放律与盲测闭环** | **`<= 30 GB`** | **HTCondor + Kubeflow 协同** | **`~254 GPU-h`** | **`~12–14 天`** |

---

## 5. Gen6 数据治理、反泄漏与独立验证宪章（Governance Charter）

### 5.1 官方 `MC 10085–10088` 与历史样本完整权限账本（`[Fact]` 核验自 Polars & `cache_manifest.json`）

| 数据资产 / 分区 | `chunk_id % 20` | 精确规模（非空） | Gen6 访问权限与唯一用途 | 强制防护措施 |
| :--- | :---: | ---: | :--- | :--- |
| **`Gen6-Train`** | `0..9` (`5` 模折) | `2,547,939`（`F30: 86,112`, $\nu_\tau$: `229,986`） | **读写训练**（全量 `2.55M` 流式或 $K=5$ 折外 OOF 采样） | 严禁同折样本内挖掘；单元测试断言 `oof_overlap == 0` |
| **`Gen6-Screen`** | `10` | `252,980`（`F30: 8,539`, $\nu_\tau$: `22,999`） | **早停与校准专用**（温度 $T$、CARL、二次变形、EB Pull、Tong/CRC 切点） | 严禁参与主干梯度反传 |
| **`Gen6-Val-Dev`** | `11` | `252,653`（`F30: 8,540`, $\nu_\tau$: `22,998`） | **日常研发消融与 Pilot 选型**（已承接 Stage 331–337 七阶段选型历史） | 不得充当最终唯一盲测证明 |
| **`Gen6-Holdout-Int`（新洁净内部盲测）** | **`12` 剔除 `2k` `is_legacy_tune_screen`** | **`250,000`**（Gen5 接触次数严格为 **`0`**） | **只读封存 (`0o444`)；仅限 Stage G6-3 冻结后单次盲测** | `Gen6SealAuditGuard` 默认阻断；解封须验 SHA-256 清单与显式人工授权 |
| **`Gen6-Reserve-Holdout` + 旧回归锚** | **`13` 剔除 `6k` `is_legacy_tune6k`** | `246,000` 休眠备用 + `6,000` 回归锚 | `6k` 仅作跨代回归对照；`246k` 休眠留作 Gen7 或 `r==12` 消费后备用 | 默认封存零读取 |
| **`Gen6-Pure-SSL`** | **`14`** | `251,978`（`F30: 8,420`，**`0` 真值列**） | **纯无标签自监督（P1）与无标签特征蒸馏（P3）专用** | 物理无真值列；严禁合并任何真值或进入监督验证 |
| **`RETIRED Dev-Holdout (r == 15)`** | **`15`** | `252,000` | **永久退役**（已在 Stage 337 解封消费，且 S329 曾无标签 SSL 使用） | 严禁用于 Gen6 HPO、选型、校准或宣称“新盲测” |
| **`SEALED Cal-A / Cut-B`** | **`16..17` / `18..19`** | `1,006` ROOT 文件（`~1.006M`，未测量） | **最高级永久封存**（仅留合作组论文/TDR 终版经人类书面批准解封） | `Gen6SealAuditGuard` 硬锁 `r >= 16` 与目录正则，违禁访问严格 `0` |
| **退役缺陷样本黑名单** | `10035–10084`, `l2_ssl_300k`, `v6_clean_v3` `shards/100..149` | — | **永久禁止进入训练/主评估**（仅允许非封存 `v6_clean_v3 train/val` 做跨模拟版本系统误差探针） | 路径级黑名单阻断 |

### 5.2 反泄漏与可复现性执行铁律

1. **运行时内核审计钩子**：按 [07_implementation_ready_technical_design.md](./07_implementation_ready_technical_design.md) 扩展 `sys.addaudithook` 升级为 `Gen6SealAuditGuard`，在所有 Python/C++ 加载器入口硬拦截违禁路径与 `r_mod20` 集合（`r >= 16`, `r == 15`, `r == 12 \setminus \text{Tune2k}`, `r == 13 \setminus \text{Tune6k}`），并将 `seal_violations == 0` 写入每份运行 JSON。
2. **五套自动化门禁测试（`tests/test_gen6_*.py`）**：① 形状与契约单测（`test_gen6_unit_and_shapes.py`）；② 零真值泄漏 `Gate-A`（置乱所有真值张量前向输出最大绝对差 `== 0.0`）与单事例 `i.i.d. (<= 1e-5)`（`test_gen6_truth_leakage.py`）；③ 掩码零泄漏测试（篡改被遮掩硅层/闪烁体站原始击中，重算 `v_anchor_mm`/`o_route`/径迹后可见分支输出差 `== 0.0`，`test_gen6_masking_leakage.py`）；④ `bf16 + fp64` 数值稳定性与梯度有限性测试（`test_gen6_numerical_stability.py`）；⑤ `RN-LA` 精确似然比契约与 `K=5` OOF 重叠计数 `== 0` 验证（`test_gen6_statistical_contracts.py`）。
3. **阶段报告与提交契约**：每个阶段（G6-0 / G6-1 / G6-2 / G6-3）完成后立即在 `workbook/YYYY-MM-DD_stageNN_topic.md` 撰写符合 `AGENTS.md` 五要素的中文阶段报告，连同代码与配置做 Angular Conventional Commit（例如 `feat(gen6): add mcs-uot cross-modal fusion`），严禁将大型数据或 checkpoints 纳入 Git。
