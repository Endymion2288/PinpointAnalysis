# Pinpoint-Gen6 受控实验路线图、强制训练前审计、算力编排与数据治理宪章

- **文档定位**：Pinpoint-Gen6 总体技术路线文档 **Deliverable 5**（Priority-#1 全像素分辨率实验路线、强制性独立子代理逐行代码与物理审计门禁 `G6-Audit / G1–G7`、四阶正交实验阶梯、量化验收门禁、双平台算力规划与数据治理宪章）。
- **关联文档**：
  - 现状与瓶颈审计：[01_current_architecture_and_bottleneck_audit.md](./01_current_architecture_and_bottleneck_audit.md)
  - 领域文献综述：[02_comprehensive_literature_review.md](./02_comprehensive_literature_review.md)
  - 16 项候选研究提案：[03_candidate_research_proposals.md](./03_candidate_research_proposals.md)
  - 统一 Gen6 架构设计：[04_proposed_gen6_architecture.md](./04_proposed_gen6_architecture.md)
  - 优先级评估与发表战略：[06_prioritisation_and_publication_strategy.md](./06_prioritisation_and_publication_strategy.md)
  - 可直接实施工程规范：[07_implementation_ready_technical_design.md](./07_implementation_ready_technical_design.md)
  - 全像素分辨率专题深度研究：[08_full_pixel_resolution_study.md](./08_full_pixel_resolution_study.md)
- **基线日期与合规声明**：2026-12-02；纯规划与治理文档，未提交任何训练或 HTCondor/Kubeflow 作业，对所有封存数据集（`Cal-A` / `Cut-B` / `Confirm` / `r >= 16` 及原始 `r == 15` 预测文件）保持零读取（`r == 15` 历史数值仅引自 Stage 337 既定归档摘要）。
- **认识论标注契约**：文中一切历史指标、硬件吞吐、源码位置、`Pinpoint_G4` 常数与数据集计数均标注 **`[Fact]`**；所有面向 Gen6 的预期增益、墙钟估算与缩放预测均标注 **`[Hypothesis]`**；未测量项严格注明 **`未测量`**。

---

## 0. 强制性训练前独立子代理逐行代码与物理审计门禁（Hard Gate `G6-Audit` / `G1–G7`）

### 0.1 核心治理红线：自动化单元测试是必要条件，但绝非充分条件

Gen5 审计与全像素专项审计（[01_current_architecture_and_bottleneck_audit.md](./01_current_architecture_and_bottleneck_audit.md)、[08_full_pixel_resolution_study.md](./08_full_pixel_resolution_study.md)）反复证明 **`[Fact]`**，最具破坏力的缺陷往往能顺利通过常规自动化单测却在物理上造成 `16×–470×` 劣化：例如 `geometry_p0.py:455` 用 `det_w/nx` 替代精确节距导致边缘 `+9.6/+11.2 μm` 漂移、`rn_la_and_stage2.py:1144` 静默切片 `max_pix=2048` 砍掉 `20.57%–76.29%` 真 $\tau$ 簇、`silicon_tracker.py:1265` 硬加 `150 μm` 方差地板致盲 `86.7%` 的 1-prong $\tau$、`fast_rdf_extractor.hpp:1027` 导致 `48a9e3d` 二次饱和压顶 `9,102.5 PE`、`calorimeter_desat.py:1293` 读错 `"spec_feat"` 键名令 $(p_{\mu,x}, p_{\mu,y}) \equiv 0$ 以及 `Stream B` 1D 排序 `4:1` 混池将 `9.748 mm` 跨度簇混为单一 token。

因此，**`G6-Audit` 被确立为横跨 `Stage G6-0`、`G6-1`、`G6-2`、`G6-3` 全周期的零豁免硬阻断门禁**：
1. **全新独立子代理逐行审计（Zero Author Context）**：在向 HTCondor 或 Kubeflow 提交**任何**训练、预训练或大规模特征提取作业之前，所有新增或修改的代码模块（C++ 提取器、数据加载器、模型层、损失函数、训练与评估脚本）**必须**交由一名**全新启动、零作者上下文（fresh subagent）**的独立审计代理，从 **Line 1 至 EOF 逐行审阅源码**；
2. **官方上游逐字对账（Verbatim Ground-Truth Parity）**：审计代理必须将代码中的每一项几何常数、物理公式、张量键名、截断边界与数值精度，**逐字交叉核验**自官方 `Pinpoint_G4` 源码（`geom.mac`、`DetectorConstruction.cc`、`PixelSD.cc`、`ScintSD.cc`、`FaserSD.cc`、`AnalysisManager.cc`）、官方样本生成管线及仓库内兄弟模块；
3. **强制签署放行凭证**：仅有自动化单测全绿不得触发作业提交；必须同时归档包含审计代理逐项核验结论与 Git/配置 SHA-256 的 `pre_train_audit_signoff.json` 后，方可执行算力投放。

### 0.2 `G6-Audit` 七大强制门禁清单（`G1–G7`，零容忍逐项签署）

| 门禁编号 | 审计对象与逐行代码核验内容 | 零容忍硬验收门槛 | 关联自动化测试（详见 `07`） |
| :---: | :--- | :--- | :--- |
| **G1. 几何与物理常数对齐** | 逐行对齐 `Pinpoint_G4:geom.mac / DetectorConstruction.cc / PixelSD.cc / ScintSD.cc / FaserSD.cc`：锁定精确节距 `0.020800 × 0.022800 mm`（根除 `det_w/nx` `+9.6/+11.2 μm` 漂移）；Provenance 门控强制**单次 ENC 守卫**（防 `48a9e3d:PixelSD.cc:191-224` 全量 `16,489` 精确 `0.000360 MeV` 暗击中遭 `fast_rdf_extractor.hpp:1160` 离线二次 ENC 错砍为 `~8,245`）、防 `48a9e3d` 二次饱和与 `DiffSensor` 二次 `3.0 μm` 扩散；启用 `17/580 μm` SCT 涂抹 + `0.1 mm` 去重；`NOMAD` 收到非零 3D `(pmu_x, pmu_y, pmu_z)` | 边缘像素坐标残差 **`== 0.00 μm`**；`48a9e3d` 零二次饱和/零二次 ENC/零二次扩散 | `test_gen6_full_pixel_resolution.py` |
| **G2. 零静默截断与暗噪保真** | 全链路逐行排查 `fast_rdf_extractor.hpp -> build_csr_cache_rdf.py -> DataLoader -> Encoder`，彻底清除隐藏截断（`max_pix=2048`、`4096`、`max_points=384`、`max_per_plane=64`、`256+256`、`top_k=20`）；核验保留全部 `15` 层硅平面（`6 Front + 6 Interm + 3 IPT`）与 `e2_interm` 全 `54` 站 | 清洁 `0.00%` 截断；注入 **`16,489`** 个 `0.117 MIP` 暗像素后真 `1.0 MIP` $\tau$/charm 簇保留率 **`> 99.5%`** | `test_gen6_full_pixel_resolution.py` |
| **G3. 原生 `20.8 μm` 保持与无地板验证** | 逐行核查全部空间池化、网格化与几何拟合代码：严禁 `> 100 μm` 硅栅格化（废 `2,000 μm` FISTA）与 1D 混池（废 `9.75 mm` Stream B）；严禁写死 `p=8 GeV` 宽窗、`120 GeV` 动量封顶或 `> 20 μm` 人工方差地板（废 `150 μm` Billoir 地板）；严禁 `10 μm` 薄硅单层入射角伪回归 | 合成 `100 GeV` 单径迹 2 平面反推 IP 误差实测 **`< 12.0 μm`**（`48a9e3d` 扩散体制 **`< 7.5 μm`**） | `test_gen6_full_pixel_resolution.py` |
| **G4. 零真值与零掩码泄漏** | 核查 `Gen6ObservableBatch` 与 `forward()` 零读取任何真值列、`rn_log_u7` 或 `pos_idx`；核查 `Phase-0C` / `SRD-PixelJEPA` 物理剔除被遮蔽硅层/闪烁体站后在线重算 `v_anchor_mm`/`o_route`；核查 `LUPI` 学生流物理剥离 `pix_*` | `Gate-A == 0.0`；遮蔽篡改差 **`== 0.0`**；`LUPI` 学生硅篡改差 **`== 0.0`** | `test_gen6_truth_leakage.py`, `test_gen6_masking_leakage.py` |
| **G5. 封存、OOF 与单事例 `i.i.d.`** | 核查 `Gen6SealAuditGuard` 硬阻断 `r >= 16`、`r == 15`、`r == 12 \setminus \text{Tune2k}`、`r == 13 \setminus \text{Tune6k}`；`r == 14` 物理 `0` 真值列；$K=5$ OOF 折间 `chunk_id` 交集为空；全模型 `0 BatchNorm`、无批分位数路由 | `seal_violations == 0`；`oof_overlap == 0`；`B=1 vs B=128` **`i.i.d. <= 1e-5`** | `test_gen6_statistical_contracts.py` |
| **G6. 精度、硬件 AMP 与计算图健康** | 核查全部 `is_bf16_supported(including_emulation=False)`（含 `gen5` 4 处旧调用点，防 T4 退化）；`NDIVE-Billoir-v2`/`Skew-DCA`/`Profile-INFERNO-v2` 锁 `IEEE-FP64`，半松弛 Sinkhorn/光锥 `Cl(1,3)` 锁 `FP32`；核查训练步主机同步次数与小样本 `N=64` 20 步过拟合健康度 | 训练步 `.item()/.any()` **`== 0`**；零 NaN/零死梯度；Stage-2 主头漂移 **`== 0.0000`** | `test_gen6_numerical_stability.py`, `test_gen6_unit_and_shapes.py` |
| **G7. 压力测试与吞吐包络签署** | 正式投放前实测 `FlopCounterMode` 单事例 GFLOPs、峰值 VRAM、吞吐与 `StressGen6-Realistic` 冒烟结果，写入 `pre_train_audit_signoff.json` | 硅分支 `< 6.5 GFLOPs/活性例`；`B=128` 峰值 VRAM **`< 10 GB`**（适配 `MIG 1g.12gb`）；吞吐 **`>= 800 evt/s`** | `pre_train_audit_signoff.json` + 独立子代理签署 |

---

## 1. 总体分阶受控实验阶梯（`G6-Audit` 守门 + Priority-#1 全像素轨并行演进）

### 1.1 设计原则：单一强模型家族 + `Engine 0` 全像素优先并行推进

基于 Stage 336/337 实证 **`[Fact]`**（`AttnReg` 与 `ZeroMHA` 在全 4 域权重均为 `0.0%`，4 种子 `E5-0B` 在 `r == 15` 6/8 指标反超 13 模型集成）与全像素物理审计 **`[Fact]`**（`>75%` $\tau$ 带电子体处于像素节距受限区，`Front30` 距 `E2-I` 真值天花板有 `24.4 pp` 鸿沟），Gen6 采用**单一统一强主干家族 `PinpointGen6UnifiedNet`（`Engine 0` 原生 `20.8×22.8 μm` 全像素前端 + `Engines I–III`）**，并确立**双轨并行、优先收割全像素红利**的实验调度策略：
- **Priority-#1 主攻轨（`Engine 0` 全像素分辨率利用）**：`Pilot-0A` $\to$ `Pilot-0B (P0-PixA)` / `Pilot-0C (P0-PixB)` / `Pilot-0D (P0-PixC + P0-PixD)` 在 Stage G6-0/G6-1 获最高优先级资源配额，直接解锁 `Front30`、`Interm150` 与 `IPT+InBore` 的微米级物理上限；
- **并行推进轨（`Engines I–III` 与长线扩展）**：`Pilot-1..8` 在同一 `Gen6-P0` 清洁基线上同步独立验证高速无偏训练引擎（`D-1/P4`）、粒子级跨模态关联（`P2/C-2`）、零漂移尾部闭合（`D-2/P6`）、全探测器预训练与 `ScintOnly` 蒸馏（`P1/P3`）及基础物理算子（`B5-1/B5-2/P5`）。

![Controlled Experimental Roadmap and 3x4 IsoFLOP Scaling Plan](figures/fig4_controlled_experimental_roadmap_and_scaling.png)

> *全像素 `Engine 0` 物理尺度阶梯与硬件流程详见 [08_full_pixel_resolution_study.md](./08_full_pixel_resolution_study.md) 及 [fig5_full_pixel_resolution_pipeline.png](figures/fig5_full_pixel_resolution_pipeline.png)。*

```mermaid
flowchart TD
    AUD0["HARD GATE G6-Audit (Mandatory Fresh-Subagent Line-by-Line Audit G1-G7)\nZero Author Context | Verbatim Pinpoint_G4 Parity | Unit Tests Alone NEVER Sufficient"]
    S0["Stage G6-0: Gen6-P0 Clean Baseline + Lossless R3 mmap_dir + 4x Engine\nExact 20.8000x22.8000 um Pitch | Fix 6 Bugs | StressGen6-Realistic | ~16 GPU-h"]
    G0{"Gate G6-0 + Re-Audit G1-G7\n0.00% Trunc | 100 GeV IP < 12 um | Throughput >= 3.5x\nGate-A == 0.0 | Mask-Leak == 0.0 | Overfit-64 PASS"}

    subgraph S1["Stage G6-1: Parallel Isolated Pilots on Fixed 800k (M=3 Indep. Seeds, 6-22 GPU-h/pilot, ~159 GPU-h total)"]
        subgraph S1P0["PRIORITY #1 TRACK — Engine 0: Full 20.8x22.8 um Pixel Resolution (~60 GPU-h)"]
            P0A["Pilot-0A [R3 Base, 8h]\nLossless R3 + Exact Pitch\nZero-Trunc + Zero-Floor Billoir"]
            P0B["Pilot-0B [P0-PixA, 16h]\nSmartPixStampNet 7x7 MDN\nPA-FlatFormer 4D-nD-RoPE\nRay-Sheared Foveal-DeepCore"]
            P0C["Pilot-0C [P0-PixB, 16h]\nEnergy-Adaptive J_stack\nShared-Hit Triplet-Kink GNN\nX0(z) Kink + IPT-Spec 0.091-0.155mrad"]
            P0D["Pilot-0D [P0-PixC+D, 20h]\nEDmamba 86.4K + Cross-Plane SRD\n2.0 um PixelJEPA (r=14)\nDiffSensor erf + Split-UOT/LUPI"]
        end

        subgraph S1ENG["PARALLEL TRACK — Engines I/II/III & Beyond-5 (~99 GPU-h)"]
            P1A["Pilot-1 [D-1, 12h]\nOrthoPLE-FAMO + Muon/WSD"]
            P1B["Pilot-2 [D-2+P6T, 6h]\nSpectral-Tail-HydraLoRA\nUnbinned INFERNO-v2"]
            P1C["Pilot-3 [P2, 14h]\nMCS-UOT & PID-CoMM (7.8M)"]
            P1D["Pilot-4 [C-1/C-2/B5-1, 22h]\nHGPflow + Brem-KalmanNet\nTopoDecay-MIParT + True-LCAG"]
            P1E["Pilot-5 [P1, 16h]\nSuperJEPA + Pure-SSL r=14\nvs 16-ep WSD Scratch"]
            P1F["Pilot-6 [P3, 9h]\nM3-VarJEPA Surprise + LUPI"]
            P1G["Pilot-7 [P5, 8h]\nCleanFastMTT-v2 vs 5D FMPE"]
            P1H["Pilot-8 [B5-2+P6D, 12h]\nTransport-Hydra + Cl(1,3)-GATr\nDiffDigit Asym Birks"]
        end
    end

    G1{"Gate G6-1 (Per Pilot) + Fresh-Subagent G6-Audit Sign-Off\nPaired McNemar/DeLong p < 0.01 | Zero cond_BA3/Pull/ECE Regression\nFull-Pixel Gates: 100 GeV IP < 12 um, >99.5% Dark Retention, 3p Split"}

    S2["Stage G6-2: Causal Composition (Engine 0 + Engines I-III) & 3x4 IsoFLOP Scaling\nAdditive Check -> Pass-1 OOF 3-Way -> N in {11.0M, 21.5M, 35.5M} Full-Pix (8.0/18.5/32.0M Centroid) x D in {400k..2.55M+Pure-SSL}\nFlagship M=4 Truly Independent End-to-End Seeds | ~146 GPU-h"]
    G2{"Gate G6-2 (Dev-Val r=11 Pre-Freeze) + Final Fresh-Subagent G6-Audit\nAdditive Gain > 0 | Raw Gate 1 <= 0.05 & Raw Gate 2 < 1.30\nIndep-Seed Gate 4 2t CV < 4.5% | 9/9 PV Pulls | Wilks & Hermans PASS"}

    S3["Stage G6-3: 48a9e3d Full-Pixel StressGen6 & One-Shot Gen6-Holdout-Int (r=12)\n16,489 Dark Pix + 3 um Diff + 10 Hot Cols + Asym Birks + 17/580 um SCT + v6_clean_v3\nGit + SHA-256 Freeze -> Single Unlock r=12 (250k) | ~19 GPU-h"]
    SEAL["PERMANENT SEAL INTACT\nCal-A (r=16..17) & Cut-B (r=18..19) = 0 Access\nr=15 Permanently Retired"]

    AUD0 -->|SIGNED G1-G7| S0
    S0 --> G0
    G0 -->|PASS| S1
    G0 -->|FAIL: Fix & Re-Audit| AUD0
    S1 --> G1
    G1 -->|KEEP Winners Only| S2
    G1 -->|KILL Non-Performers| S2
    S2 --> G2
    G2 -->|PASS & Freeze SHA-256| S3
    G2 -->|FAIL: Calibrate on r<=11| S2
    S3 --> SEAL
```

### 1.2 各阶段精确执行内容与因果解耦设计

#### Stage G6-0：`Gen6-P0` 清洁基线、无损 `R3` 全像素 `mmap_dir` 与高吞吐编译底座（`~16 GPU-h`）
在投入任何模型 Pilot 前，须先通过 **首次全量 `G6-Audit (G1–G7)`** 逐行审计，并将 [01_current_architecture_and_bottleneck_audit.md](./01_current_architecture_and_bottleneck_audit.md) 与 [08_full_pixel_resolution_study.md](./08_full_pixel_resolution_study.md) 暴露的全部确定性缺陷一次性剥离修补：

1. **无损 `R3` 全像素与物理前端升级（`Gen6-P0 + R3 Data`）**：
   - 升级 `fast_rdf_extractor.hpp` 与 `build_csr_cache_rdf.py --format mmap_dir`（详见 [07_implementation_ready_technical_design.md](./07_implementation_ready_technical_design.md)）：**删除 `N_MAX_CLUSTERS = 4096` 与 `max_pix = 2048` 截断**，输出 `14 B/cl` 全形态簇主表（含 `dc_box, dr_box, sig_c, sig_r, sig_cr, emax_frac, n_pix, n_peaks`）+ 变长 `n_pix >= 2` 原始像素副表（数学 100% 无损等价全原始像素）+ `pix_parent_tid (int32)`、`pix_parent_pdg (int16)`、`sig44_label (uint8)`、`mc_provenance_id (uint8)`、`sim_diffusion_um (float32)`；按 `r_mod20 in 0..9` 生成 10 分片（5 模折 `{0,1}..{8,9}`）零拷贝 `numpy.memmap` 目录及 `Pure-SSL (r == 14)` 纯观测零真值 `mmap_dir`；
   - 修复 `geometry_p0.py:455-456` 硬锁精确硬件节距 **`0.020800 × 0.022800 mm`**（根除边缘 `+9.60/+11.20 μm` 漂移）；
   - 增加 MC Provenance 开关根除 `48a9e3d` 双重 SiPM 饱和（`9,102.5 PE` 压顶）；强制开启真实 FASER SCT 涂抹（$\sigma_x = 0.58\,\text{mm}, \sigma_y = 0.017\,\text{mm}$）与 `0.1 mm` 去重；剔除 `dbbdb51` 受污染的 `f_late > 2.5 ns` 通道并引入 Rényi 第 3 光电子时间重合成；接入零真值暗噪安全排序键 `edep > 0.24 MIP || n_pix >= 2` 作为默认基线保护（待 `Pilot-0D` 升级为 `Pinpoint-EDmamba`）。
2. **源码缺陷清零与 `4×` 高吞吐引擎（`Gen6-P0 Engine`）**：
   - 修复 `expert_e2_interm` `st_h[:, :18, :]` 截断为全 54 站；修复 `calorimeter_desat.py:1293` 读取真实 `"spec_feat"` 恢复非零 $(p_{\mu,x}, p_{\mu,y})$；修复 `PreLNResGate2D` 空体素 `GroupNorm` 偏置渗漏；裁剪零使用的 `sally_head`（`68,115` 参数）与 23 列死零填充；
   - 落地 `Gen6TrainEngine`（`P4 + D-1`）五支柱吞吐栈：单反传 `O(1)` 缓存缩放替代 10-pass/双反传 `PerBranchEMAGradCapper`、清零全部训练/推理 `.item()/.any()` 同步、消除 `3×` 重复 `pairwise_skew_dca_fp64`、修复全部 `is_bf16_supported(including_emulation=False)`、启用 GPU 端 CSR 散射 + `pin_memory=True` + 8 档静态桶 `torch.compile(mode="reduce-overhead")` + `B = 256`。
3. **诚实基准双锚点建立**：
   - **锚点 `G6-Ref-Legacy`**：冻结的 Gen5 `E5-0B` 在全新 **`StressGen6-Realistic`**（真实 `16,489` 泊松暗像素、`3.0 μm` 电荷扩散、`17/580 μm` SCT、Rényi 时间、非对称 $e/h$ Birks）下做零重训体检；
   - **锚点 `G6-P0`（`~7.65M`, `train800k`, `M = 4` 独立端到端种子, NVIDIA `bf16` + 几何 `fp64`）**：验证提速 $\ge 3.5\times$、吞吐 $\ge 850\text{ evt/s}$、实测精确单事例 GFLOPs，并同步产出 **`G6-P0-Scratch`（`8 ep` 与 `16 ep` 等算力）** 与 4 独立种子原 Phase-0B **`G6-P0-0B`** 对照基准。

#### Stage G6-1：Priority-#1 全像素轨（`Pilot-0A..0D`）与并行引擎轨（`Pilot-1..8`）单因子正交 Pilot（`~159 GPU-h`）
每项 Pilot 在投入训练前均须针对其增量代码补签 **`G6-Audit (G1–G7)`**；全部固定在 `train800k`（统一 `Gen6-P0` 清洁输入、统一 NVIDIA Ampere/Hopper `bf16` + 几何 `fp64`、**$M = 3$ 颗真正独立端到端种子**）上运行，覆盖 [03_candidate_research_proposals.md](./03_candidate_research_proposals.md) 全部 **16 项候选提案**：

##### Priority-#1 轨：Engine 0 全像素分辨率专项 Pilots（最高优先级，总计 `~60 GPU-h`）

| Pilot 编号 | 对应提案与分支 | 唯一变更变量（相对 `G6-P0`） | 强制内部对照与单因子消融 | 单种子 / 总预算 (`M=3`) |
| :---: | :--- | :--- | :--- | :---: |
| **Pilot-0A** | **`R3` Base**（无损底座 + 节距锁 + 去地板基线） | 仅解除像素链路截断与 `150 μm` 地板（不改模型家族核心结构） | 精确剥离“修 Bug/去截断”净增益：① `C0`（旧 `2048/384/64/256+256` + `+9.6 μm` 漂移 + `2 mm` FISTA + `9.75 mm` Stream B）$\to$ `C1`（无损 `R3` 零截断 + 精确 `20.8000×22.8000 μm` + 关 FISTA/Stream B 混池）；② `B0`（保留 `150 μm` Billoir 地板）vs `B1`（移除 `150 μm` 地板，验证 `100 GeV` 单迹 IP `< 12 μm` 与 `9/9 Pulls`） | `1.5 h` / **`~8 GPU-h`** |
| **Pilot-0B** | **`P0-PixA`** (`Pinpoint-FoveaPix-SplitNet`) | 将硅前端升级为全像素无损拆分与中央凹视网膜（`4.32M` 硅端，纯 PyTorch） | 严格 5 阶单因子消融（基于 `Pilot-0A C1`）：① `C1`（纯标量质心 `PA-FlatFormer`）$\to$ `C2`（`+14B` 形态标量，不读原始像素）$\to$ `C3`（`+SmartPixStampNet 7×7` 2D MDN 拆簇 + 异方差 $\hat{\boldsymbol{\Sigma}}$，按首层真值间距 `<50 μm` vs `>50 μm` 检验 3-prong 拆簇净增益！）$\to$ `C4`（`4D-nD-RoPE` vs `0.25`-px 离散体素编码）$\to$ `C5`（`+Ray-Sheared Foveal-DeepCore 4×6×64×64 @ 20.8 μm` 等参对照） | `1.8 h` / **`~16 GPU-h`** |
| **Pilot-0C** | **`P0-PixB`** (`SubPixel-MicroVertex-KinkGraph`) | 将硅微顶点与径迹后端升级为全 15 层无地板能量自适应微顶点/折角图（`2.65M`） | 严格 4 阶单因子消融（基于 `Pilot-0B`）：① 固定均值 MCS vs 宽域 `[0.5, 2500] GeV` 能量不确定度边际化精确层叠积分 $J_{\text{stack}}$ + $\chi^2(2)$ `Pull-Cal`；② 排他边图 WCC vs 共享击中四态 `Triplet-Kink GNN`（`ETX4VELO` + `Sigmoid` 非互斥掩码）；③ 无材料先验 Kink vs 周期钨/空气密度比 $\Lambda_{\text{mat}}^{\text{kink}}$；④ 子系统掩码消融（仅 `Front30` vs `+Interm150` vs **`+IPT (0.091–0.155 mrad; Y 弯折面 0.100/0.155 mrad) ↔ Spec` 缝合**） | `1.8 h` / **`~16 GPU-h`** |
| **Pilot-0D** | **`P0-PixC + P0-PixD`** (`EDmamba + SRD-PixelJEPA + DiffSensor + Split-UOT/LUPI`) | 挂载全像素 Stage-0 去暗噪、原生 `2.0 μm` 跨层预训练与 `dbbdb51 ↔ 48a9e3d` 可微 CMOS 共训 | 三组正交核心验证：① **去噪基准**（`PixDark ∈ {1e-5, 3e-5}` + `10` 热像素列）：静态 `>0.24 MIP` vs 有监督 `EDmamba (86.4K)` vs **零真值 `Cross-Plane SRD` 自标定 `EDmamba`**；② **预训练地板消融**（等总 GPU-h）：从头监督 vs `675 μm` 地板 vs **原生 `2.0 μm` Laplace + `7×7` 形态填补 + `Pure-SSL r==14` + 6D 拐折惊喜度**；③ **传感器迁移与微-宏桥接**：`dbbdb51`-only vs **`DiffSensor-FullPix` (`3×3 erf` + `2× MIP` + ENC/Dark)** 双向泛化矩阵 + `Split-MCS-UOT` / 全像素 `LUPI` (`D0..D3`) | `2.4 h` / **`~20 GPU-h`** |

##### 并行推进轨：Engines I / II / III 与 Beyond-5 单因子 Pilots（同步并行，总计 `~99 GPU-h`）

| Pilot 编号 | 对应提案与分支 | 唯一变更变量（相对 `G6-P0`） | 强制内部对照与单因子消融 | 单种子 / 总预算 (`M=3`) |
| :---: | :--- | :--- | :--- | :---: |
| **Pilot-1** | **D-1** (`OrthoPLE-FAMO-WSD`, Eng II) | 训练器与顶层任务路由（零数据/零底层改动） | ① `O(1)` 固定缩放 vs `PrimaryFlooredEMAFAMO` vs 瓶颈 `Feature-FairGrad`；② `4-Regime MoE` vs `ObservableFiLM-TaskPLE`（等参）；③ `AdamW+Cos` vs `Muon(2D, lr=2e-3)+AdamW(LLRD=0.85)+WSD` vs `+15% Physics-SAM` | `1.5 h` / `~12 GPU-h` |
| **Pilot-2** | **D-2 + P6-Tail** (`Gen6TailProfileStage2`, Eng III) | 仅替换 Stage-2 尾部适配与推断优化（挂载于冻结 Stage-1 检查点） | ① Stage-1 `Head-A`；② 原冻结 `StratumRoutedNPHeadV3`；③ 无谱约束 LoRA vs 谱约束 `Tail-HydraLoRA(r=16, \|\|\Delta W\|\|_2\le 0.25)` + HT `SOPA-pAUC`；④ `+\mathcal{R}_{\text{Martingale-Tail}}$；⑤ `+Unbinned-Profile-INFERNO-v2`（预缓存 `(H^0, H^{±k})` 切向） | **`0.75 h`** / **`~6 GPU-h`** |
| **Pilot-3** | **P2** (`MCS-UOT & PID-CoMM`, Eng I) | 仅替换 `GatedResidualMultimodalFusion` 与全局 `InfoNCE`（严格等参 `~7.8M`） | 5 阶逐级消融：`B0`（全局融合）$\to$ `B1`（仅 `PID-CoMM` `[S\|\|U]`）$\to$ `B2`（无锥偏置 `124`-token 注意力）$\to$ `B3`（+Highland MCS 锥偏置）$\to$ `B4`（+5 步 `FP32` 半松弛 Dustbin Sinkhorn） | `1.8 h` / `~14 GPU-h` |
| **Pilot-4** | **C-1 + C-2 + B5-1**（粒子流与重味衰变三子开关，Eng I） | 拆为 3 组独立子实验（先等参 `~7.8M`，再放开 `18.5M/21.5M`；若 `Engine 0` 胜出则 `4a` 仅测其上挂接 `HGPflow`） | **`4a (C-1)`**：`MaskFormer + FP64 NDIVE + HGPflow`（含 `16,489` 原始暗噪 [旧双 ENC 下 `~8,245`]）；**`4b (B5-1)`**：`Brem-Molière-KalmanNet` (`0.65M`) vs 等参高斯因子图 vs 无切向锥 GRU；**`4c (C-2)`**：`pix_parent_tid` 真值修复 vs `+CleanFastMTT-v2/3D NOMAD` vs `+MIParT + Ultrametric True-LCAG + 7-node Topographs` vs `+抗淹没正交池化 [z_iso\|\|z_bulk\|\|z_kin]` | `1.5–2.2 h` / `~22 GPU-h` |
| **Pilot-5** | **P1** (`Phase-0C SuperJEPA`, Dir A) | 仅替换全探测器 Phase-0B 预训练与微调锚定 | **强制等算力硬对照**：① `16 ep` WSD Scratch（等总曝光）vs 原 `Phase-0B`；② `+Sophon-44`；③ `+Zero-Leakage SuperJEPA + 分域 SIGReg + Tobit + Sonata`；④ `+Pure-SSL (r==14, 252k)`；⑤ `+DINOv3 Gram` 锚定 vs `LLRD=0.85` | `2.6 h` / `~16 GPU-h` |
| **Pilot-6** | **P3** (`M3-VarJEPA & LUPI`, Dir B) | 挂载 `385k` 变分世界模型与 `Front30 -> ScintOnly` 特权蒸馏 | ① 确定性 `MMoE` 潜预测 vs 变分异方差 `M3-VarJEPA (CSD/ELBO)`；② 单独开关 `8D` $\mathcal{H}_{\text{null}}$ Physical Surprise 注入；③ 全局蒸馏 vs 前景能量掩码相对站对齐 `Si+Cal -> Cal-Only` LUPI | `1.8 h` / `~9 GPU-h` |
| **Pilot-7** | **P5** (`TauShell-FMPE`, Beyond-5) | 替换 `FastMTT_4d` 并升级下游 `CARL` 校准护栏 | ① 原 `FastMTT_4d`；② 纯解析修复 `CleanFastMTT-v2`（0 参数）；③ 等参 `421k` 确定性点回归 MLP；④ `5D OT-CFM` `TauShell-FMPE`（固定 `Gen6-Screen` 阈值保 `i.i.d.`）+ 潜流支撑度/逐箱 $N_{\text{eff}}$ 校准器 | `1.6 h` / `~8 GPU-h` |
| **Pilot-8** | **B5-2 + P6-Digit** (`Transport-Hydra + Cl(1,3)-GATr + DiffDigit`, Beyond-5) | 纵深物质预算 SSM 主干 + 光锥 `FP32` 几何代数头 + 量能器非对称 Birks 响应 | ① 普通双向 `Hydra` vs $\Delta z$ `Hydra` vs $(\Delta X/X_0, \Delta L/\lambda_I)$ `Transport-Hydra`（加时间剥离盲测）；② 非等变 Transformer vs 纯洛伦兹 vs 可控破缺 `Plücker-Cl(1,3)-GATr`（扫描 `25%/50%/100%` `Front30` 曲线）；③ 有/无量能器 `DiffDigit` 非对称 $e/h$ Birks 随机化 | `1.9 h` / `~12 GPU-h` |

#### Stage G6-2：`Engine 0 + Engines I–III` 累加因果组合、$3 \times 4$ IsoFLOP 缩放与全量 `2.55M` 旗舰定型（`~146 GPU-h`）
进入组合前须由独立子代理对完整合龙代码复签 **`G6-Audit (G1–G7)`**：
1. **单家族累加因果组合（`~28 GPU-h`）**：按物理层级逐块装入统一主干 `PinpointGen6UnifiedNet`，每步验证配对 McNemar / DeLong 增益严格为正且无负干涉：
   - `Step C0`：`Gen6-P0 + Win(Pilot-1 D-1)`（高速低方差 `Gen6TrainEngine` 底座）；
   - `Step C0-Pix`：**`+ Win(Pilot-0A/0B/0C Engine 0 全像素前端与全 15 层微顶点/折角图)`**（验证原生 `20.8 μm` 增量独立闭合）；
   - `Step C1`：`+ Win(Pilot-3 P2 / Pilot-4 C-1, C-2, B5-1 / Pilot-8 B5-2 优胜组件)`（收敛为统一能量守恒 `Split-MCS-HGPF-UOT` 粒子流 + `TopoDecayReasoner`）；
   - `Step C2`：`+ Win(Pilot-0D P0-PixC/D + Pilot-5 P1 + Pilot-6 P3)`（合入 `EDmamba` + `2.0 μm SRD-PixelJEPA` + `SuperJEPA` + `Pure-SSL r==14` + `DiffSensor` + 全像素 `LUPI`）；
   - `Step C3`：`+ Win(Pilot-2 D-2 / Pilot-7 P5 / Pilot-8 DiffDigit)`（挂接零漂移 `Gen6TailProfileStage2` + 预缓存切向 `Unbinned-Profile-INFERNO-v2` + 校准护栏）。
2. **Pass-1 挖掘偏差三方统计对照（`1.6M` 规模，`~16 GPU-h`）**：直接对照 `In-Sample Pass-1` vs **`K=5` Chunk-Modulo OOF Pass-1** vs **`2.55M` Zero-Weight WSD Streaming**，定量验证消除 `-12.1%` 样本内 Top-5% 背景枯竭偏差对 `Gate 1` 校准斜率与 `0.1% FPR` 效率的净改进。
3. **受控 $3 \times 4$ 二维 IsoFLOP 缩放扫描（`~60 GPU-h`）**：固定优胜 `PinpointGen6UnifiedNet` 架构，横扫 **`Gen6-S (~11.0M Full-Pix / ~8.0M Centroid)`** / **`Gen6-M (~21.5M Full-Pix / ~18.5M Centroid)`** / **`Gen6-L (~35.5M Full-Pix / ~32.0M Centroid, Top-2 激活 ~28.0M / ~24.5M)`** × `400k-OOF` / `800k-OOF` / `1.6M-OOF` / `2.55M-Full Zero-Weight WSD (+ 252k Pure-SSL)`，拟合分域双曲面缩放方程 $L_{\text{tail}}^{(r)}(N_r, D_{\text{eff}}^{(r)}) = E_r^{\text{phys}} + A_r N_r^{-\alpha_r} + B_r (D_{\text{eff}}^{(r)})^{-\beta_r}$，锁定最优算力配比与物理渐近线 $E_r^{\text{phys}}$。
4. **旗舰定型（$M = 4$ 真正独立端到端种子，`~42 GPU-h`）**：以 4 颗互不共享任何预训练权重的独立种子（`seeds = {101, 102, 103, 104}`）在统一 NVIDIA H100/A100 `bf16` + 几何 `fp64` 上全流程训练；在 `Gen6-Val-Dev (r == 11)` 上验证全部统计门禁后提交终版 **`G6-Audit`** 冻结审查。

#### Stage G6-3：`48a9e3d` 全像素系统误差闭合与 `Gen6-Holdout-Int (r == 12)` 一次性盲测（`~19 GPU-h`）
1. **跨模拟版本与全像素硬件鲁棒性终审**：在升级版 **`StressGen6-Realistic`**（按 `48a9e3d:PixelSD.cc:191-224` 单次 ENC 规范注入全量 `16,489` [`PixDark=1e-5`] 与 `49,467` [`PixDark=3e-5`] 精确 `0.000360 MeV` 原始暗像素 [注：`~8,245` 仅属旧 `fast_rdf_extractor.hpp:1160` 离线二次 ENC 产物]、`10` 条固定热像素列、`3.0 μm` `erf` 电荷扩散 + `35 μm` 合并簇压力测试、非对称 $e/h$ Birks、Rényi 时间、`17/580 μm` SCT 涂抹、`PixEff -5%`、`E-scale ±5%`）及非封存 `v6_clean_v3`（`48a9e3d` 5 组配对系统误差分片 + `W184-EPPS21 NC Charm`）上无重训检验零崩溃迁移。
2. **冻结清单与单次盲测**：全部后处理参数（`Bag5ResMLPCARL` + 逐箱 $N_{\text{eff}}$ 护栏 + 二次变形回归器 + `Tong NP / CRC` 切点 + `EB PV Pulls` + 温度 $T$）严格仅在 `Gen6-Screen (r == 10)` 拟合冻结；在干净 Git 工作树提交 `roadmap/gen6/gen6_pre_holdout_freeze_manifest.json`（含 40 位 Git commit SHA、全模型与校准器 SHA-256 及 `G6-Audit` 终审签字）；经人类明确授权后，对洁净未触碰的 **`Gen6-Holdout-Int (r == 12 \setminus \text{Tune2k}, 250,000 事例)`** 执行**唯一一次**前向推理与全套预注册验收。**`Cal-A (r=16..17)` 与 `Cut-B (r=18..19)` 全程零接触、永久保持封存。**

---

## 2. 严格实验对照规程（根除全部 Gen5 历史混杂源）

| 对照纪律 | Gen5 历史混杂教训（`01` 审计 `[Fact]`） | Gen6 强制执行硬规程 |
| :--- | :--- | :--- |
| **1. 等算力与等曝光对照** | `E5-0B` 获 `8.8–9.6M` 总曝光而 `E5-Unified-SWA` 仅 `6.4M`，缺 `12–14 ep` 从头对照 | 任何预训练方案（`SRD-PixelJEPA` / `SuperJEPA` / `Phase-0B` / `VarJEPA`）**必须**配对同等总曝光与同等墙钟 GPU-h 的 WSD 从头训练对照 |
| **2. 等参数与结构归因剥离** | `EC-1..6` 参数 `1.14M–9.01M`、`bs 64–512` 混杂；`E2-G -> EC-1` 三改动捆绑 | 所有架构 Pilot（`0B`, `0C`, `P2`, `C-1/2`, `B5-2`）先与去截断基线做等参/等算力剥离消融，再于 G6-2 放开 `21.5M / 35.5M`（Full-Pix，对应质心基线 `18.5M / 32.0M`） |
| **3. 独立初始化种子铁律** | `e5_0b_800k_s42..44` 复用同一 `400k` 预训练主干，伪造 `±0.07%` 低方差并低估 `Gate 4` | Pilot 至少 $M = 3$ 颗、旗舰与 `Gate 4` 必须 **$M = 4$ 颗从预训练第一步起 100% 独立**的随机种子；manifest 断言各预训练主干 SHA-256 两两不等 |
| **4. 统一数值精度与硬件一致性** | `E5-0B` 将 3 颗 MI100 `fp16` 与 1 颗 H100 `bf16` 种子混算均值/方差 | 同一实验矩阵及进入 `Gate 4` 的全部种子**强制统一 NVIDIA Ampere/Hopper+ `torch.bfloat16` + `IEEE-FP64` 几何核**；MI100 `fp16` 仅跑独立并行消融与无监督初筛 |
| **5. 强制训练前独立审计 + 6 套单测** | 单测无法发现 `det_w/nx` 漂移、`max_pix=2048` 截断、`150 μm` 地板与 `48a9e3d` 双饱和 | 任何训练前必须完成 **独立新子代理 `G6-Audit (G1–G7)` 逐行审阅** + 全量运行 [07_implementation_ready_technical_design.md](./07_implementation_ready_technical_design.md) 全部 **6 套自动化测试**（含 `test_gen6_full_pixel_resolution.py`） |
| **6. 统一配对统计显著性报告** | 部分 Stage 334 消融为单种子 `n=1`；Stage 336 缺同种子配对 SWA 对照 | 全部主比较在 `Gen6-Val-Dev (252,653 事例, 146 chunks)` 上输出：**配对精确 McNemar 检验**（`1%/0.1% FPR`）、**配对 DeLong 检验**（`W184 Charm AUROC`）与 **`chunk_id` 整群块自助法（`B = 2,000`）95% CI** |

---

## 3. 四维评估指标体系与逐阶 Go / Pivot / Kill 量化门禁

### 3.1 完整四维强制记分卡（新增全像素微米级专属验证项）

1. **Primary Physics Metrics（核心物理目标）**：
   - `Full-Target` 与 `Front30_obs` 切片内精确 `1.0% FPR` 与 `0.1% FPR` 下 $\nu_\tau$ 效率（二项 95% CI 与整数 `TP/N_tau, FP/N_bg` 计数）；
   - `Full-Target` 与 `Front30_obs` `Tau vs W184 Charm AUROC`（配对 DeLong SE）；
   - **分 $\tau$ 衰变道效率（`1% / 0.1% FPR`）**：$\tau \to e\nu\bar{\nu}$ (`label_7 == 3`)、$\tau \to \mu\nu\bar{\nu}$ (`label_7 == 4`)、$\tau \to \text{had}+\nu_\tau$ (`label_7 == 5`，细分 **1-prong [$d_0 < 150\,\mu\text{m}$ 子集]** 与 **3-prong [首层间距 `< 50 μm` 合并簇子集]**)；
   - **分 5 类背景拒斥倍数（固定 `20%` 与 `10%` 信号效率下的 $1/\text{FPR}_c$）**：`eCC_light`、`eCC_charm`、`muCC_light`、`muCC_charm`、`NC`；
   - **冻结工作点实测 FPR**：`Gen6-Screen` 锁定 `Tong NP (δ = 0.05)` 与 `Conformal CRC` 在 `α ∈ {10%, 5%, 1%, 0.1%}` 下实测背景通过率及 95% 置信上界；
   - **2 吨 HL-LHC 物理发现显著度**：主口径 `mc8588_exact`（$S_\tau = 40.0, B_{\text{tot}} = 13,300.0$）与副敏感度口径 `stage330_fiducial` 的 $Z_{0,\text{sys}}^{2\text{t}}$、$\sigma_\mu^{\text{profile}}$ 及相对 4 子箱分箱法的增益倍数。
2. **Auxiliary, Multi-Task & Full-Pixel Micro-Vertex Metrics（硬红线：非 $\tau$ 味精度严禁退化）**：
   - `Full-Target` & `Front30_obs` `BA4`、`NLL`（原始 + 温度校准）、`15-bin ECE`、`Brier Score`；
   - **非 $\tau$ 条件三分类 `cond_BA3 (e / μ / NC)`**（硬红线：相对 `Gen6-P0` $\Delta\text{cond\_BA3} \ge -0.10\text{ pp}$）；
   - **全像素微米级重建指标**：① 合成 `100 GeV` 单迹 2 平面 $\sigma_{d_0}$ [`μm`]；② `Front30` & `ScintOnly` `PV XY / |ΔZ|` 中位误差 [`μm` / `mm`] 与 **`9/9` 分域 Student-$t(\nu=3)$ Pulls 落在 `[0.85, 1.15]`**；③ `25–50 μm` 合并多径迹簇双峰拆解召回率/纯度；④ `1-prong` Kink 纵向交点误差 $\sigma_{z,\text{kink}}$ 与钨板核散射拒斥率；⑤ `IPT-Spec` 缝合后 `> 1 TeV` 缪子相对动量分辨率与 OS dimuon 电荷错判率；⑥ `True-LCAG` 7 类 Macro-F1 与超度量非法树环路违背率；
   - **分 4 观测体制明细表**：`Front30_obs`、`Interm150_obs`、`ScintOnly_obs`、`InBore-Muon_obs` 独立指标。
3. **Robustness & Statistical Closure Metrics（全像素 `48a9e3d` 稳健性与无分箱闭合）**：
   - 独立 $M = 4$ 种子间 `T@1%/0.1%` 标准差与 `Gate 4 2t CV`（严格 `< 5.0%`，目标 `< 3.5%`）；
   - **`StressGen6-Realistic` 硬件偏移矩阵**：`PixDark ∈ {1e-5 (16,489 raw; 旧双 ENC 下 ~8,245), 3e-5 (49,467 raw)}` + `10` 条固定热像素列（实测真 $\tau$ 像素保留率与 `false_front30_rate`）、`3.0 μm` `erf` 扩散单迹假分裂率、`PixEff -5%`、非对称 $e/h$ Birks、`E-scale ±5%`、Rényi 时间、`17/580 μm` SCT 涂抹与 `v6_clean_v3` 跨版本迁移；
   - **升级版 ATLAS 5-Gate 严格闭合**：未修正 `raw Gate 1`（5 类斜率误差 `<= 0.05` 且 $\max_c |\mathbb{E}[e^{g_c}] - 1| \le 0.03$）、未修正 `raw Gate 2 < 1.30`（同步报告逐箱 $N_{\text{eff,bin}} \ge 25$）、`Gate 3`（5 项系统误差二次形变 `< 1.30`）、`Gate 4`、`Gate 5`（$\ge 4.0\times$）、`Wilks (2,000 toys, KS p > 0.05)`、`Hermans SBC (1,000 draws, max_err <= 0.030)`。
4. **Compute & Engineering Efficiency Metrics（强制实测，消除 `未测量` 缺口）**：
   - 总参数量与激活参数量 [M]；`FlopCounterMode` 实测前向/训练 **GFLOPs**（单活性硅事例 & 全批均摊）；峰值 VRAM [GB]；吞吐 [evt/s]；单种子 GPU-h；单事例推理延迟 [ms/evt, `B=1` & `B=256`]。

### 3.2 逐阶段与逐 Pilot 量化 Go / Pivot / Kill 决策门禁表

| 阶段 / Pilot | **Go（通过并晋级）量化门槛** | **Pivot（调优复测）条件** | **Kill（坚决淘汰）判据** |
| :--- | :--- | :--- | :--- |
| **Hard Gate `G6-Audit`** | 全新独立子代理完成 Line 1–EOF 源码逐行审查，**`G1–G7` 全部 7/7 签署通过**且 6 套单测全绿 | 任一项 `G1–G7` 不通过：立即打回修复并重新启动新子代理复审 | **零豁免**：未签署严禁提交任何 HTCondor / Kubeflow 作业 |
| **Stage G6-0** (`Gen6-P0 + R3`) | 吞吐 $\ge 3.5\times$ `E5-0B`（H100 MIG $\ge 850\text{ evt/s}$）；`R3` 提取 `0.00%` 截断、边缘节距残差 `== 0.00 μm`；`Dark-Safe` 保护下 `16,489` 暗噪真 $\tau$ 簇保留 `> 99.5%` 且 `F30 T@1%` 衰减 `< 1.5 pp`；`Overfit-64 < 0.05` | 吞吐 `2.5–3.5×`（排查 `torch.compile` graph break 或残留同步点） | 不允许跳过，必须修至全绿 |
| **Pilot-0A** (`R3` Base + 去地板) | 仅去截断/去模糊 + 去 `150 μm` 地板实现 `100 GeV` 合成 IP **`< 12.0 μm`**、`F30 T@1% >= +2.0 pp`（$p < 0.01$）、`Interm150/IPT` 击中 100% 恢复且 `9/9 PV Pulls` 保持 `[0.85, 1.15]` | IP 精度达标但 `PV Pulls` 轻微过自信（`> 1.15`）：调整动量先验下限与 Student-$t$ IRLS 自由度后复测 | 若去地板后无法闭合 `PV Pulls` 且 `F30 T@1%` 无正增益 |
| **Pilot-0B** (`P0-PixA` `FoveaPix-SplitNet`) | 相对 `Pilot-0A C1` 净增 `F30 T@1% >= +3.5 pp`（McNemar $p < 10^{-4}$）或 `F30 W184 AUROC >= +0.015`；`25–50 μm` 合并双径迹拆解率 **`> 75%`**（`48a9e3d` **`> 85%`**），3-prong `<50 μm` 子集效率显著提升；硅峰值 VRAM `< 2.0 GB` | `PA-FlatFormer + SmartPixStampNet` 显著胜出而 `Foveal-DeepCore` 边际 `< +0.5 pp`：保留前者、裁剪中央凹分支省算力 | 等参下相对 `C1` 净增 `< +1.0 pp` 或单径迹假分裂率 `> 10%` |
| **Pilot-0C** (`P0-PixB` `MicroVertex-KinkGraph`) | 在 `Pilot-0B` 基础上再净增 `F30 T@1% >= +3.0 pp` 或 `F30 T@0.1% >= +3.0 pp`（重点核验 **`d_0 < 150 μm` 1-prong $\tau$ 子集**）；`F30 PV XY` 压低至 **`< 90 μm`** 且保持 `9/9 Pulls`；`IPT-Spec` 缝合令 `InBore T@1% >= +1.5 pp` 且 `>1 TeV` $\mu$ 动量分辨率改善 `>= 20%` | 仅 `J_stack + Triplet-Kink` 有效而 `IPT-Spec` 边际 `< +0.5 pp`（或反之）：拆解保留有效子模块 | `9/9 Pulls` 崩塌、1-prong `d_0 < 150 μm` 无统计显著提升（$p > 0.05$） |
| **Pilot-0D** (`P0-PixC + P0-PixD`) | ① `PixDark ∈ {1e-5, 3e-5}` + `10` 热像素列下 `EDmamba / Cross-Plane SRD` 真 $\tau$ 像素保留 **`> 99.7%`** 且 `48a9e3d` 亚像素质心无退化（`< 4.0 μm`）；② `2.0 μm SRD-PixelJEPA (+ r==14)` 击败等算力从头对照与 `675 μm` 地板（`F30 T@1% >= +1.5 pp`）；③ `DiffSensor` 使 `dbbdb51 -> 48a9e3d` 迁移衰减 **`< 2.0 pp`** 且单迹假分裂 `< 3%`；④ `LUPI` 使 `ScintOnly T@1% >= +1.0 pp` | `EDmamba + DiffSensor` 达标但 `SRD-PixelJEPA` 落后等算力从头训练：保留 `EDmamba + DiffSensor + Split-UOT`，停用像素掩码预训练 | `EDmamba` 不优于静态 `>0.24 MIP` 或 `DiffSensor` 未改善 `48a9e3d` 迁移 |
| **Pilot-1** (`D-1` `OrthoPLE-FAMO-WSD`) | 吞吐较 `GradCapper` $\ge 1.8\times$ 且同 `800k` `Full T@1% >= +0.5 pp`（$p < 0.01$）、`cond_BA3` 退化 $\le 0.10\text{ pp}$、独立 3-seed `Gate 4 CV < 4.5%` | 加速达标但精度持平（`[-0.2, +0.5] pp`）：保留 `O(1) FAMO + WSD` 底座，单独裁剪 `PLE` 或 `Muon` | `Full T@1%` 掉 $> 0.3\text{ pp}$ 或 `ECE > 0.005` 或破坏 `9/9 Pulls` |
| **Pilot-2** (`D-2 + P6-Tail`) | **主任务漂移严格为 `0.0000`**；相对冻结 Stage-1 `Head-A` 取得 `Full T@0.1% >= +0.8 pp` 或 $Z_{0,\text{sys}}^{2\text{t}} \ge +8\%$（McNemar $p < 10^{-4}$）；且 **`raw Gate 1 <= 0.05` 与 `raw Gate 2 < 1.30`** | `T@0.1%` 提升 `+0.4~0.8 pp` 或 `raw Gate 2 ∈ [1.30, 1.50]`：调紧 `g_max_cap ∈ [4.5, 5.0]` 与 `kappa_l` | 相对 `Head-A` 净增 `< +0.3 pp` 或 `raw Gate 2 > 1.60` 或推理开销 $> 20\%$ |
| **Pilot-3** (`P2` `MCS-UOT & PID-CoMM`) | 等参 `7.8M` 下 `F30 T@1% >= +2.0 pp`（$p < 0.01$）或 `F30 W184 AUROC >= +0.012`（DeLong $p < 0.01$），且 `Full T@0.1% >= +0.8 pp`，无 `ScintOnly` 退化 | 仅 `PID-CoMM` 或仅 `MCS-Cone` 有效而 Sinkhorn 持平：仅合入有效子模块 | 等参对比下 `F30 T@1% < +0.8 pp` 且 `W184 AUROC < +0.005` |
| **Pilot-4** (`C-1 / C-2 / B5-1`) | **`4a (HGPflow)`**：`F30 T@1% >= +2.0 pp` 且 `16,489` 原始暗噪（旧双 ENC `~8,245`）下衰减 `< 1.5 pp`；**`4b (Brem-Kalman)`**：1-prong $\tau$ vs `eCC` `T@1% >= +2.0 pp`；**`4c (TopoDecay)`**：`F30 W184 AUROC >= +0.015` 且高 $y>0.7$ `T@0.1% >= +10%` 相对增益 | 某子模块有效但耗时 $> 2\times$：优化 kernel 或只采纳高 ROI 子模块（如 `4b + 4c` 合入 `Engine 0 + P2`） | 匈牙利匹配坍缩或 `PV XY` 劣化；`4b/4c` $p > 0.05$ |
| **Pilot-5** (`P1` `SuperJEPA + Pure-SSL`) | **必须击败等算力 `16 ep` WSD Scratch 对照**（`Full T@1% >= +0.8 pp`, $p < 10^{-4}$）且混入 `r==14` 带来正向增益（`A3 > A2`）+ `48a9e3d`/Birks 退化收窄 `>= 25%`；`test_mask_invariance == 0.0` | 击败原 `Phase-0B` 但未超 `16 ep` Scratch：保留 `Sophon-44 + Tobit + Gram` 锚定并调低掩码率 | 落后于 `16 ep` Scratch 或 `Pure-SSL r==14` 负迁移（`A3 < A2 - 0.2 pp`） |
| **Pilot-6** (`P3` `VarSurprise-Distill`) | `ScintOnly T@1% >= +1.0 pp`（$p < 10^{-4}$）且 `ScintOnly PV XY` 改善 `>= 8%`（推理零增量）；或 `8D Surprise` 单独使 `Full T@0.1% >= +0.6 pp` | 仅 LUPI 有效而 `Surprise` 无贡献（或反之）：拆解保留有效一半 | `ScintOnly` 增益 `< +0.4 pp` 且 `PV` 无改善 |
| **Pilot-7** (`P5` `TauShell-FMPE`) | `FMPE` 击败 `F1` 解析修复版 `CleanFastMTT-v2` 与 `F2` 等参 MLP（`F30/Full T@0.1% >= +0.6 pp`），且 5D 后验 `SBC KS p > 0.05`、校准护栏助 `raw Gate 2 < 1.30` | 若 `F1` 拿走绝大部分增益而 `FMPE` 边际 `< 0.5 pp`：主线保留 `F1` + 校准护栏，`FMPE` 留作 $E_\nu$ 展开论文支线 | 后验坍缩或推理延迟 $> 5\times$ |
| **Pilot-8** (`B5-2 + P6-Digit`) | `Transport-Hydra` 在 `ScintOnly/Interm150` `T@1% >= +1.2 pp` 且时间剥离跌落 `< 0.3 pp`；`Cl(1,3)-GATr` 在 `Front30 25%–50%` 少样本区显著胜出或全量 `tau_mu/3p T@0.1% >= +10%` 相对增益 | `Transport-Hydra` 强而 `Cl(1,3)-GATr` 全量持平：单采 `Transport-Hydra` 替换量能器主干 | `bf16/fp32` 数值不稳或全面落后 `Pilot-3/4` 主干 |
| **Stage G6-2**（组合 + 缩放 + 旗舰） | 单一旗舰家族（`Engine 0 + Engines I–III`, $M=4$ 独立种子）在 `Gen6-Val-Dev` 达标：**`Full T@1% >= 26.0%`**, **`Full T@0.1% >= 12.0%`**, **`F30 T@1% >= 40.0%`**, **`F30 PV XY <= 90 μm`**, **`F30 W184 >= 0.895`**, **`Z0_sys,2t >= 1.40σ`**, `9/9 Pulls`, `raw Gate 1 <= 0.05`, `raw Gate 2 < 1.30`, 独立 `Gate 4 2t CV < 4.5%`, `Wilks & Hermans PASS` | 某个 `Gate` 边缘未过（如 `raw Gate 2 ∈ [1.30, 1.40]`）：仅在 `r <= 11` 收紧校准护栏，严禁提前触碰 `r == 12` | 全量 `2.55M + 21.5M/35.5M (Full-Pix) [18.5M/32.0M Centroid]` 较 `800k` 净增 `< +1.5 pp` 时立即排查 OOF/精度并重估物理上限 |
| **Stage G6-3** (`Gen6-Holdout-Int r==12` 盲测) | 预注册全项验收：`G6-Audit` 终审签字、`seal_violations == 0`, `Gate-A == 0.0`; `Full T@1%` 相对 `Dev-Val` 衰减 `<= 0.8 pp`; `4/4` Tong NP 切点 `FPR <= α`; `5/5` ATLAS 原始门全通过; 全像素 `StressGen6-Realistic` 下 `48a9e3d` 退化 `< 3.5 pp` | 若仅 `Gate 1/2` 出现新样本统计涨落：如实报告诊断结果，**严禁在 `r == 12` 上调参重跑**（如需新迭代须退役 `r == 12` 并启用 `Gen6-Reserve-Holdout r == 13 \setminus \text{Tune6k}`） | 任何盲测泄漏或绕过 `G6-Audit` 立即作废结果 |

---

## 4. 算力、无损 `R3` 存储与双平台基础设施执行规划（HTCondor + Kubeflow，纯规划零提交）

### 4.1 磁盘存储与无损 `R3` `mmap_dir` 缓存成本核算

1. **EOS 存储空间（`/eos/home-x/xcheng/FASER/Pinpoint/results/gen6/`）**：实测 `/eos/home-x/xcheng` 所在池可用 **`1.6 PB`**（使用率 `62%`）**`[Fact]`**；采用 `build_csr_cache_rdf.py --format mmap_dir` 输出未压缩 `numpy.memmap` 分片目录（规避 `.npz` zip 归档不支持 `mmap_mode='r'` 及 zlib CPU 解压瓶颈），并在前版 `~38 GB` 质心 `mmap_dir` 基础上增补无损 **`R3` 全像素表（`+12.7 GB [dbbdb51]` 至 `+24.6 GB [48a9e3d dark-safe]`）**，全套 `r <= 14` EOS 新增总占用 **`~51–63 GB`**（占可用池 `< 0.004%`）：
   - **全量 `Gen6-Train` `2.55M`（`r_mod20 in 0..9`，10 分片 `shards_r0..9_mmap/`）**：
     - 硅无损 **`R3`**（`14 B/cl` 全形态主表 `15.55 GB` + 变长 `n_pix >= 2` 原始像素副表 `0.86 GB [dbbdb51]` / `9.02 GB [48a9e3d dark-safe]` + `pix_parent_tid/sig44` 真值 `5.55 GB`）：**`21.96 GB` (`dbbdb51`) / `30.12 GB` (`48a9e3d`)** **`[Fact]`**（来源：`08_full_pixel_resolution_study.md` 实测表）；`Foveal-DeepCore` `6×64×64` 原生像素窗由 GPU 在线散射生成，**额外磁盘开销 `0.00 GB`**；
     - 仅活性硅子集 **`Front30_obs + Interm150_obs`（`88,200` 事例）`R3` 原始+簇表**：合计仅 **`2.30 GB` (`dbbdb51`) / `3.44 GB` (`48a9e3d`)** **`[Fact]`**，可全量常驻节点 RAM/NVMe 支撑高速 `Pilot-0A..0D` 迭代；
     - 量能器/磁谱仪/标量未压缩 `mmap` 分片：`~14–16 GB`；单进程峰值主机内存 RSS 严格 **`< 3.5 GB`**（完美兼容 `MIG 1g.12gb` 的 `14.5 GB` RAM 上限）；`train800k` 通过紧凑索引清单零拷贝切片 `r=0..9`，无需额外磁盘副本；
   - **`Gen6-Screen (r==10)` & `Gen6-Val-Dev (r==11)`（各 `253k`）**：`R3` + 量能器/谱仪各 `~3.6–4.5 GB`；
   - **`Gen6-Pure-SSL (r == 14, 252k)` 纯观测零真值 `mmap_dir`**：`~3.0–3.8 GB`（`0` 真值列，与 `r=0..9` 构成 `10+1` 统一分片）；
   - **`Gen6-Holdout-Int (r == 12 \setminus \text{Tune2k}, 250k)` 只读封存 `mmap_dir`（`chmod -R 444`）**：`~3.0–3.8 GB`（仅在 Stage G6-0 生成并由 `Gen6SealAuditGuard` 锁死）；
   - **CPU 预处理耗时**：依托现有 C++ `libfast_rdf_extractor.so`（扩展 ~90 行无截断 `R3` 代码）+ Polars `0.18`（16–32 核多线程，规避 `LCG_108_cuda` 中 `pyarrow` 缺少 `zstd` 解码器的问题 **`[Fact]`**），HTCondor CPU 5-折并发生成全套 `r <= 14` 无损 `R3` `mmap_dir` 仅需 **`~35–40 分钟`** `[Hypothesis]`。
2. **AFS Home 空间（`~/condor/Pinpoint/gen6/`）**：严格仅存放轻量化 `.sub` 与 `.sh` 提交脚本（总计 `< 5 MB`），全部作业日志、JSON、图表与模型权重写入 `/eos/home-x/xcheng/FASER/Pinpoint/results/gen6/`。

### 4.2 HTCondor 与 Kubeflow 双平台精确调度策略

- **HTCondor 提交策略（主力大规模并行，统一 `NVIDIA bfloat16`）**：
  - 提交前强制检查 CERN 全部可用 `schedd` 队列长度与空闲状态（如 `condor_status -schedd` 对比 `bigbird20.cern.ch` 等），选择最空闲且兼容 GPU 作业的 `schedd` 并记录选择依据；
  - 硬件选卡约束：`require_gpus = (((Capability =!= undefined && Capability >= 8.0) || regexp("H100", DeviceName)) && GlobalMemoryMb >= 10000)`（严格排除 V100 `sm_70`；`Gen6-L (35.5M Full-Pix / 32.0M Centroid)` 与 `B=512` 作业限定 `GlobalMemoryMb >= 24000` 如 `H100 MIG 2g.24gb / 3g.47gb / H100 NVL / A100-40GB`；`Engine 0` `B=128` 活性硅峰值总 VRAM `< 10 GB`，全面兼容 `MIG 1g.12gb`！）；
  - 作业申请 CPU 核数 `4–6` 核匹配 `OMP_NUM_THREADS=4` 与双缓冲 `pin_memory` 预取线程，启用 Stage-1 / WSD 稳态点原子落盘防抢占丢失。
- **Kubeflow 并行编排策略（`1 NVIDIA GPU + 2 AMD MI100 GPUs`）**：
  - **1× Kubeflow NVIDIA GPU（H100 NVL / A100 / Blackwell）**：专责低延迟交互式开发、**`G6-Audit` 实测 `G3/G6/G7` 门禁验证**、`Pilot-0A` 基准标定、`Pilot-2 (D-2)`（`< 1 h`/run）、`Pilot-7 (P5)`、`Stage G6-3` 全像素 `StressGen6-Realistic` 扰动与 `2,000` Wilks + `1,000` Hermans SBC 闭合；
  - **2× Kubeflow AMD Instinct MI100（ROCm `fp16`）**：**严格执行硬件精度隔离红线——严禁将 MI100 `fp16` 种子与 NVIDIA `bf16` 种子混入同一家族的 `Gate 4` 方差统计。** 充分利用其免费并行算力执行自洽独立任务：① `Pure-SSL (r == 14)` 无监督 `Cross-Plane SRD` 与 `RankMe`/掩码率初筛；② `Pinpoint-EDmamba` `PixDark ∈ {1e-5, 3e-5}` + 热像素列压力扫描；③ `Dual Gate-A` 与全量 `v6_clean_v3` 跨版本推理诊断。
  - 启动 Kubeflow 作业前若检测到用户凭据未登录，按 `AGENTS.md` 规范先行提醒用户登录。

### 4.3 全周期算力与显存总预算表（Python 精确核验，`[Hypothesis]` 基于 `4×` `Gen6TrainEngine` 加速栈估算）

| 阶段 | 核心任务清单 | 预估峰值 VRAM | 分配后端 | 预计 GPU-h（NVIDIA 等效） | 预计墙钟工期（并行） |
| :--- | :--- | :---: | :--- | ---: | :---: |
| **Hard Gate `G6-Audit`** | 全新独立子代理 Line 1–EOF 源码逐行审计 + `Pinpoint_G4` 对账 + 6 套单测（跨全部阶段守门） | `4–8 GB`（冒烟） | Kubeflow NV（单步检验） | `~0 GPU-h`（计入各阶段） | `每阶 0.5 天` |
| **Stage G6-0** | 无损 `R3` `mmap_dir`（HTCondor CPU `~40 min`）+ `Gen6-P0` 4 独立种子（`8/16 ep` Scratch + Phase-0B）+ `StressGen6-Realistic` + `G7` 标定 | `10–14 GB` | Kubeflow NV + HTCondor CPU/GPU | **`~16 GPU-h`** | `1.5–2 天` |
| **Stage G6-1（Priority-#1 全像素轨）** | `Pilot-0A (8 h)` + `Pilot-0B P0-PixA (16 h)` + `Pilot-0C P0-PixB (16 h)` + `Pilot-0D P0-PixC/D (20 h)`（$M=3$ 独立种子 + 全套单因子消融） | `9–16 GB`（硅端 `< 2.0 GB`） | HTCondor GPU 优先并行 + Kubeflow NV/MI100 | **`~60 GPU-h`** | `2.5–3 天`（与下轨并行） |
| **Stage G6-1（并行引擎轨）** | 8 大单因子正交 Pilot：`Pilot-1 (12 h)` + `Pilot-2 (6 h)` + `Pilot-3 (14 h)` + `Pilot-4 (22 h)` + `Pilot-5 (16 h)` + `Pilot-6 (9 h)` + `Pilot-7 (8 h)` + `Pilot-8 (12 h)` | `11–18 GB` | HTCondor GPU 并行 + Kubeflow NV/MI100 | **`~99 GPU-h`** | `4–5 天`（两轨并行合计 `~5–6 天`） |
| **Stage G6-2** | `Engine 0 + Engines I–III` 累加组合（`~28 h`）+ Pass-1 OOF 三方对照（`~16 h`）+ $3\times 4$ IsoFLOP 缩放（`~60 h`）+ 旗舰 $M=4$ 独立端到端种子（`~42 h`） | `16–30 GB` | HTCondor H100/A100 主力并行 | **`~146 GPU-h`** | `6–7 天` |
| **Stage G6-3** | 全像素 `StressGen6-Realistic`（`16,489/49,467` 暗噪 + `3 μm` 扩散 + `10` 热列）+ `v6_clean_v3` + 5-syst + `2k Wilks/1k Hermans` + **`r == 12` 一次性盲测** | `14–22 GB` | Kubeflow NV + 20-core CPU | **`~19 GPU-h`** | `1.5–2 天` |
| **全计划合计** | **完整 Gen6（`Engine 0` 全像素优先 + `Engines I–III` + 缩放律 + `r==12` 盲测闭环）** | **`<= 30 GB`** | **HTCondor + Kubeflow 协同** | **`~340 GPU-h`** | **`~15–18 天`** |

> *注：若 `Pilot-0B/0C` 率先通过门禁并直接承担硅微顶点前端，`Pilot-4a` 可免除重复的质心硅编码对照而直接测试 `Engine 0 + HGPflow`，实际总耗可进一步节省 `~8–10 GPU-h`（降至 `~330 GPU-h`）；上表保留保守满额 `340 GPU-h`（`16 + [60 + 99] + 146 + 19 = 340`）以免低估预算。*

---

## 5. Gen6 数据治理、反泄漏与独立验证宪章（Governance Charter）

### 5.1 官方 `MC 10085–10088` 与历史样本完整权限账本（`[Fact]` 核验自 Polars & `cache_manifest.json`）

| 数据资产 / 分区 | `chunk_id % 20` | 精确规模（非空） | Gen6 访问权限与唯一用途 | 强制防护措施 |
| :--- | :---: | ---: | :--- | :--- |
| **`Gen6-Train`** | `0..9` (`5` 模折) | `2,547,939`（`F30: 86,112`, $\nu_\tau$: `229,986`） | **读写训练**（全量 `2.55M` 无损 `R3` `mmap_dir` 流式或 $K=5$ 折外 OOF） | 严禁同折样本内挖掘；单元测试断言 `oof_overlap == 0` |
| **`Gen6-Screen`** | `10` | `252,980`（`F30: 8,539`, $\nu_\tau$: `22,999`） | **早停与校准专用**（温度 $T$、CARL、二次变形、EB Pull、Tong/CRC 切点、FMPE 固定门限） | 严禁参与主干梯度反传 |
| **`Gen6-Val-Dev`** | `11` | `252,653`（`F30: 8,540`, $\nu_\tau$: `22,998`） | **日常研发消融与 Pilot 选型**（已承接 Stage 331–337 七阶段选型历史） | 不得充当最终唯一盲测证明 |
| **`Gen6-Holdout-Int`（新洁净内部盲测）** | **`12` 剔除 `2k` `is_legacy_tune_screen`** | **`250,000`**（Gen5 接触次数严格为 **`0`**） | **只读封存 (`0o444`)；仅限 Stage G6-3 冻结并过终审 `G6-Audit` 后单次盲测** | `Gen6SealAuditGuard` 默认阻断；解封须验 SHA-256 清单与显式人工授权 |
| **`Gen6-Reserve-Holdout` + 旧回归锚** | **`13` 剔除 `6k` `is_legacy_tune6k`** | `246,000` 休眠备用 + `6,000` 回归锚 | `6k` 仅作跨代回归对照；`246k` 休眠留作 Gen7 或 `r==12` 消费后备用 | 默认封存零读取 |
| **`Gen6-Pure-SSL`** | **`14`** | `251,978`（`F30: 8,420`，**`0` 真值列**） | **纯无标签自监督（`P0-PixC`、`P1`）与无标签特征蒸馏（`P0-PixD`、`P3`）专用** | 物理无真值列；严禁合并任何真值或进入监督验证 |
| **`RETIRED Dev-Holdout (r == 15)`** | **`15`** | `252,000` | **永久退役**（已在 Stage 337 解封消费，且 S329 曾无标签 SSL 使用） | 严禁用于 Gen6 HPO、选型、校准或宣称“新盲测” |
| **`SEALED Cal-A / Cut-B`** | **`16..17` / `18..19`** | `1,006` ROOT 文件（`~1.006M`，未测量） | **最高级永久封存**（仅留合作组论文/TDR 终版经人类书面批准解封） | `Gen6SealAuditGuard` 硬锁 `r >= 16` 与目录正则，违禁访问严格 `0` |
| **退役缺陷样本黑名单** | `10035–10084`, `l2_ssl_300k`, `v6_clean_v3` `shards/100..149` | — | **永久禁止进入训练/主评估**（仅允许非封存 `v6_clean_v3 train/val` 做跨模拟版本系统误差探针） | 路径级黑名单阻断 |

### 5.2 反泄漏、全像素测试与可复现性执行铁律

1. **运行时内核审计钩子**：按 [07_implementation_ready_technical_design.md](./07_implementation_ready_technical_design.md) 部署 `Gen6SealAuditGuard`（`sys.addaudithook`），在所有 Python/C++ 加载器入口硬拦截违禁路径与 `r_mod20` 集合（`r >= 16`, `r == 15`, `r == 12 \setminus \text{Tune2k}`, `r == 13 \setminus \text{Tune6k}`），并将 `seal_violations == 0` 写入每份运行 JSON。
2. **六套自动化测试套件（`tests/test_gen6_*.py`，配合 `G6-Audit` 强制执行）**：① 形状与契约单测（`test_gen6_unit_and_shapes.py`）；② **全像素分辨率专项门禁测试**（`test_gen6_full_pixel_resolution.py`：`20.8000/22.8000 μm` 精确节距、`0.00%` 簇截断、`100 GeV` 单迹 `< 12 μm` IP、`16,489` 暗像素下 `> 99.5%` 保留、`DiffSensor` 零二次扩散）；③ 零真值泄漏 `Gate-A == 0.0` 与单事例 `i.i.d. <= 1e-5`（`test_gen6_truth_leakage.py`）；④ 掩码零泄漏测试（`test_gen6_masking_leakage.py`，遮蔽硅层/闪烁体站篡改输出差 `== 0.0`）；⑤ `bf16 + fp64` 数值稳定性与梯度有限性测试（`test_gen6_numerical_stability.py`）；⑥ `RN-LA` 似然比契约与 $K=5$ OOF 零重叠验证（`test_gen6_statistical_contracts.py`）。
3. **阶段报告与提交契约**：每个阶段（G6-0 / G6-1 / G6-2 / G6-3）完成后立即在 `workbook/YYYY-MM-DD_stageNN_topic.md` 撰写符合 `AGENTS.md` 五要素的中文阶段报告，连同代码、配置及 `pre_train_audit_signoff.json` 做 Angular Conventional Commit（例如 `feat(gen6): add lossless r3 full-pixel frontend`），严禁将大型数据或 checkpoints 纳入 Git。
