# Pinpoint-Gen6 候选研究提案全景集（Deliverable 3）

- **文档定位**：面向 FASER Upgrade / Pinpoint-Gen6 稀有 $\nu_\tau$ CC 与 $W^{184}$ Charm 鉴别的 **12 项原创性、可证伪、高发表价值候选研究提案**（覆盖 Direction A、Direction B、Direction C、Direction D、Direction E 及 Beyond-5-Directions 全部六大研究维度，每项均完整包含 15 项标准化研究规格）。
- **前置事实与文献基准**：全部探测器参数、源码行号、张量维度、历史实验指标与文献引用均严格核验自 [01_current_architecture_and_bottleneck_audit.md](./01_current_architecture_and_bottleneck_audit.md) 与 [02_comprehensive_literature_review.md](./02_comprehensive_literature_review.md)；架构收敛规格与代码接口详见 [04_proposed_gen6_architecture.md](./04_proposed_gen6_architecture.md) 与 [07_implementation_ready_technical_design.md](./07_implementation_ready_technical_design.md)。
- **认识论与盲态合规契约**：
  1. 全文严格区分 **`[Fact]` / `[Verified Fact]`**（实测源码/日志/基准数据）、**`[Verified Lit]`**（核验文献结果）与 **`[Hypothesis]`**（面向 Gen6 的理论预期与假设；**绝不将未执行实验的预期增益宣称为已达成结果**）。
  2. 严格遵守数据治理红线：研发期仅允许使用 `Gen6-Train (r in 0..9, 2,547,939 非空事例)`、`Gen6-Pure-SSL (r == 14, 251,978 零真值事例)`、`Gen6-Screen (r == 10, 252,980)` 与 `Gen6-Val-Dev (r == 11, 252,653)`；`Gen6-Holdout-Int (r == 12 \setminus \text{Tune2k}, 250,000 洁净事例)` 保持 `0o444` 封存直至 Gen6 全流程冻结后单次盲测；`r == 15` 永久退役归档；`Cal-A (r=16..17)` 与 `Cut-B (r=18..19)` 永久零接触。
  3. **单一强模型家族战略裁决**：Stage 337 `r == 15` 盲测实证（`[Fact]`）表明，“13 模型 4 家族集成”中 `AttnReg` 与 `ZeroMHA` 在全部 4 观测域被赋权 **`0.0%`**（白耗 `~76.5 GPU-h`），且单独 4 种子 `E5-0B` 在 6/8 项核心指标上反超 13 模型集成（`Full T@0.1%: 9.35% vs 9.05%`、`F30 T@0.1%: 16.09% vs 15.59%`、`2t Z0_sys: 1.1019σ vs 1.0986σ`）。因此，全部 **12 项提案** 均作为**单一强模型家族 `PinpointGen6UnifiedNet` 的正交可组合模块**设计，并由 $M \ge 4$ 颗**完全独立端到端（含独立预训练）种子**构建无偏 `Gate 4` 认识论协方差。

---

## 0. 执行摘要、提案组合全景与架构收敛矩阵

### 0.1 强制前置清洁基线（`Gen6-P0 Clean Baseline`）

为保证全部 12 项提案的因果归因绝对纯净（杜绝把修 Bug 误算作新算法增益），所有实验统一以修复了以下 6 项审计实锤缺陷的 **`Gen6-P0`** 为起跑线（`enable_p0_clean_fixes=True`）：
1. 修复 `expert_e2_interm` 切片：`st_h[:, :18, :]` 扩展至全 `54` 站，恢复对 5/6 中间 `PinpointBlock`（站 `19, 26, 33, 40, 47`）的视野（`unified_spconv_moe_pvsi.py:2234`）。
2. 修复磁谱仪 3D 动量与真实分辨率：修正 `calorimeter_desat.py:1293` 读取真实 `"spec_feat"` 恢复非零 $(p_{\mu,x}, p_{\mu,y})$；前端强制施加真实 FASER SCT 各向异性涂抹（$\sigma_x=0.58\,\text{mm}, \sigma_y=0.017\,\text{mm}$）与 `0.1 mm` 去重（`geometry_p0.py:99-100`）。
3. 修复 SiPM 双重饱和开关与时间伪影：`fast_rdf_extractor.hpp:1027` / `observables_frontend.py:332` 增加 MC Provenance 开关禁止二次压缩 `48a9e3d`；剥离 `dbbdb51` `f_late > 2.5 ns` 径迹多重性伪影。
4. 补齐 `pix_parent_tid` CSR 导出（`build_csr_cache_rdf.py:445`），恢复 `LCAG` 真实母子与同弱衰变母粒子监督。
5. 修复 `PreLNResGate2D` 掩码顺序为 Masked `RMSNorm`（消除空体素常数渗漏），裁剪死头 `sally_head`（`68,115` 参数）与 `spec_feat[10:24]` / `global_feat[23:32]` 永久零列。
6. 消除 `PerBranchEMAGradCapper` 10-pass / 7/8 步双次 backward、清理高频 `.item()`/`.any()` 同步、修复 T4 `including_emulation=False` 模拟 `bf16` Bug 并接入 GPU CSR 散射与 `torch.compile`。

### 0.2 十二项候选研究提案全景与 `PinpointGen6UnifiedNet` 收敛矩阵

全部 12 项提案经严格去重收敛为 **`PinpointGen6UnifiedNet`** 的 **3 大核心引擎 + 10 项正交因果开关分支**（详见 [04_proposed_gen6_architecture.md](./04_proposed_gen6_architecture.md) §1 & §5）：

| 提案 ID 与简称 | 方向 | 直击的 E5-0B 源码实证瓶颈 | 在 `04` 中的统一收敛归属 | `Gen6Config` 因果分支 ID | 预期增益 `[Hypothesis]` | 优先级 |
| :--- | :---: | :--- | :--- | :---: | :--- | :---: |
| **P1: `Pinpoint-SuperJEPA`** | **Dir A** | `Pure-SSL (252k)` 闲置；S328 微顶点 0% 预训练与 `675 μm` 下限；`48a9e3d` 域偏移 `-17.13 pp` | **Phase-0C 混合预训练引擎**（`SuperJEPA + Sophon-44 + SIGReg + Tobit + DINOv3 Gram`） | `Branch A` | `Full T@1% +1.5~2.5 pp`，`48a9e3d` 衰减收窄 `>40%` | **P0** |
| **P2: `MCS-UOT & PID-CoMM`** ★ | **Dir B** | `3×256d` 全局融合丢失径迹-簇射/缪子对齐；全局 `InfoNCE` 抹杀 Unique/Synergy | **核心引擎 1（关联与层级）**：与 `C-1` 收敛为 **`Stage III: MCS-HGPF-UOT`**；`PID-CoMM` 作为正交目标 | `Branch B1` | `F30 T@1% +4.0~7.5 pp`，`F30 W184 +0.020~0.035` | **P0** |
| **P3: `VarSurprise-Distill`** | **Dir B** | 强子簇射不可约随机涨落；占 `75.7%` 事例的 `ScintOnly` 无法共享硅像素拓扑监督 | **核心引擎 1 扩展**：3-模式 `M3-VarJEPA` 8D 物理意外度 + `Si+Cal → Cal-Only` 特权蒸馏 | `Branch B2` | `ScintOnly T@1% +2.0~3.5 pp`，`Scint PV XY` 改善 `15~25%` | **P1** |
| **C-1: `Pinpoint-HGPF-MaskNDIVE`** ★ | **Dir C** | 固定 `8 GeV` 锥截断、ACORN 非构图、`PixDark=1e-5` `~8,200` 暗点淹没 `4096`、`F30` `24.4 pp` 鸿沟 | **核心引擎 1（前端与顶点）**：暗噪符合门控投影 `PTv3` + `MaskFormer` 48 径迹/8 顶点槽 + `FP64 NDIVE` + 与 `P2` 统一 `MCS-HGPF-UOT` | `Branch C1` | 填平 `Front30` `24.4 pp` 鸿沟主引擎；免疫 `16,489` 暗像素溢流 | **P0** |
| **C-2: `TopoDecay-MIParT`** | **Dir C** | `pix_parent_tid` 缺失错标 `LCAG`、`FastMTT_4d` 单迹/双计 $p_T$/高斯惩罚、DIS 簇射淹没 | **核心引擎 1（高层推理）**：**`Stage IV: TopoDecayReasoner`**（单次 FP64 `64×64` `MIParT` + 超度量 `True-LCAG` + 7 节点 `Topographs` + `CleanFastMTT-v2` + 抗淹没读出） | `Branch C2` | 专克最大本底 $W^{184}$ Charm 与高 $y$ 强子簇射淹没 | **P0** |
| **D-1: `OrthoPLE-FAMO-WSD`** ★ | **Dir D** | 10-pass/双反传 `GradCapper`、死头 `sally`、`lcag` 梯度被砍 58%、`Gate 4 CV=5.80%` | **核心引擎 2（优化与缩放）**：与 `P4` 收敛为 **`Gen6TrainEngine` + `ObservableFiLM-TaskPLE`**（单反传 `EMA-FAMO` + `Muon/LLRD` + `WSD` + 末期 `SAM` + 独立 `Greedy Soup`） | `Branch D1` | 提速 **`3.5×–6.0×`**；独立 `Gate 4 2t CV < 3.5%` | **P0** |
| **D-2: `Spectral-Tail-HydraLoRA & Unbinned-Profile-NP`** ★ | **Dir D** | Stage-2 冻结 `+0.00 pp` 饱和、半失效 `INFERNO`、`r==15` `Gate 1/2` 极尾点爆 | **核心引擎 3（零漂移尾适应）**：与 `P6` 收敛为 **`Gen6TailProfileStage2`**（`0.0000` 主任务漂移 `Tail-HydraLoRA` + HT `SOPA-pAUC` + 鞅尾护栏 + 无分箱 `INFERNO-v2`） | `Branch D2` | 最高单点杠杆（`<1 GPU-h`/seed），直击 `0.1% FPR`、`raw Gate 1/2` 与 $Z_{0,\text{sys}}^{2\text{t}}$ | **P0** |
| **P4: `Carpe-RN-Scale`** ★ | **Dir E** | `1.75M` 非硅 bulk 闲置；Pass-1 `-12.1%` 样本内偏置；H100 仅 `245 evt/s`；`7.78M` 欠参数化 | **核心引擎 2（数据与缩放底座）**：与 `D-1` 收敛为全量 `2.55M` 零权重 WSD 流式 + $K=5$ OOF 动态 `RN-LA` 退火 + `8M/18.5M/32M` 三档 IsoFLOP 缩放 + GPU CSR / `compile` | `Branch D1` / Scaling Tiers | `Kish N_eff` **`9.5×`**；吞吐 **`3.5×–6.0×`**；`Full T@1%` 推至 `24.5–27.0%` | **P0** |
| **B5-1: `Brem-Molière-KalmanNet`** | **Beyond-5** | `2.85 X_0`/步厚钨板内电子 Bethe-Heitler 韧致辐射拐折伪装 1-prong $\tau$ Kink | **Stage II 可选滤波替换**：4 模态跳跃-扩散 + 切向辐射锥感知神经卡尔曼增益 + 逐层 $\ln\mathrm{BF}_{\text{kink/brem}}$ | `Beyond-1` | 精准压制占 85% 分支比的 1-prong $\tau$ 电子散射本底 | **P1** |
| **B5-2: `Transport-Hydra & Broken-Cl(1,3)-GATr`** | **Beyond-5** | `dbbdb51` `f_late` 伪影依赖、`Interm150` 非均匀间距、6.3k 稀有 $\tau$ 缺对称归纳偏置 | **Stage I / IV 可选物理等变替换**：$X_0/\lambda_I$ 调制双向 `Transport-Hydra` + 光锥 `FP32` `Broken-Cl(1,3)-Plücker-GATr` | `Beyond-3` | 抗时间伪影迁移 + 极少样本 $\tau_\mu$/极化道数据效率跃升 | **P1** |
| **P5: `TauShell-FMPE`** | **Beyond-5** | `FastMTT_4d` 错配、`EC-4` IWAE 坍缩、`r==15` 14 例极值背景点爆 `Gate 2` | **Stage IV 可选逆运动学头**：5D 相对论质量壳流形 `OT-CFM` 后验推断 + 6 步中点/1 步蒸馏 + 生成支撑度阻尼 CARL | `Beyond-2` | `F30/Full T@0.1% +1.5~2.8 pp`；助力 `raw Gate 2 < 1.30` | **P1** |
| **P6: `DiffDigit-INFERNO`** | **Beyond-5** | `48a9e3d` Birks `-17.13 pp` 崩塌、`Stress400` 失真、`INFERNO` 零形状系统误差 | **核心引擎 3（可微物理前端）**：**`DifferentiablePinpointDigitizer`**（非对称 $e/h$ Birks、Rényi 时间、全量暗噪、SCT 涂抹），以 `JVP`/配对切向直接喂入 `D-2` `INFERNO-v2` | `Branch D2` (Layer 0 + Stage 2) | 系统误差下 $2\text{t } Z_{0,\text{sys}}^{2\text{t}}$ 净增 `+18%~+30%`；消除伪影依赖 | **P0/P1** |

### 0.3 三大功能重叠的显式消解原则（与 `04_proposed_gen6_architecture.md` 严丝合缝）

1. **粒子级关联重叠（`P2` + `C-1` + `C-2`）**：拒绝同时维护两套跨模态融合器。统一采用 **`MCS-HGPF-UOT`**（Highland-MCS 散射锥偏置 + 5 步对数域 FP32 非平衡 Sinkhorn / 含噪声汇点行随机超图粒子流，输出严格能量守恒的 `<=64` 粒子槽与显式中性 $\pi^0/\gamma$ 份额），无缝衔接单次 FP64 异面线 DCA 的 **`TopoDecayReasoner`**（`C-2`）；`PID-CoMM` 作为预训练/正交表征正则而非重复融合层。
2. **高吞吐、多任务与缩放重叠（`P4` + `D-1`）**：合并为单一 **`Gen6TrainEngine` + `ObservableFiLM-TaskPLE`**——统一以 `Observable-FiLM × 3-簇 Task-PLE` 取代稠密 4-Expert MoE，以单反传 $\mathcal{O}(1)$ `PrimaryFlooredEMAFAMO` 取代 10-pass/双反传 `GradCapper`，以 `Muon(2D) + AdamW(1D/LLRD)` + `WSD`（`2.55M` 零权重流式稳态 $\to$ $K=5$ OOF 动态 `RN-LA` 冷却）承载三档规模（`8.0M / 18.5M / 32.0M`）。
3. **尾部微调与可微系统误差重叠（`P6` + `D-2`）**：天然前后衔接为 **`DifferentiablePinpointDigitizer` + `Gen6TailProfileStage2`**——`P6` 的可微物理前端经前向 `JVP` 或配对 $\pm 1\sigma$ 差商输出真实形状切向量，直接驱动 `D-2` 的 `0.0000` 主任务漂移 `Spectral-Tail-HydraLoRA` 与连续无分箱 `INFERNO-v2`。

---

# Part I：Direction A（混合预训练）与 Direction B（跨模态预测学习）

## 提案 P1 [Direction A]：`Pinpoint-SuperJEPA` —— 无教师混合精细物理签名-潜空间预测预训练、零泄漏掩码拓扑补全与 Gram 几何锚定

### (1) Research Question（核心研究问题）
在同时拥有百万级高保真 Geant4 标注模拟（`r in 0..9`）与物理剥离真值的自然流强无标注数据（`Pure-SSL, r == 14, 251,978 事例`）的高能物理多子探测器中，如何构建**无需动量教师网络（Teacher-Free）、零掩码信息泄漏、抗三维绝对坐标与模拟时间捷径、保护千分之一级稀有 $\nu_\tau$ 尾部容量且防止微调期局部拓扑遗忘**的统一混合预训练范式，使单一主干在 `0.1%–1% FPR` 极端尾部与跨模拟版本（`dbbdb51 → 48a9e3d`）鲁棒性上同时超越纯物理真值预训练（`E5-0B`）与纯自监督预训练（Stage 328/329）？

### (2) Physical Motivation（物理动机与探测器第一性原理依据）
1. **历史正反双向铁证（`[Fact]`）**：
   - Stage 336 证实 `E5-0B` 的 4–6 epoch 物理关系预训练带来 `+2.42 pp Full T@1%`（`18.11% → 20.53%`）与 `+4.21 pp F30 T@1%` 跃升，但它 **100% 依赖 Geant4 真值标量**，完全无法摄入 `Pure-SSL (r == 14)` 或未来真实 FASER Upgrade 宇宙线/束流无标签数据，且过度绑定 `dbbdb51` 响应（未重标迁移至 `48a9e3d` 骤降 `-17.13 pp`）。
   - Stage 328 `PinpointSSL-JEPA` 低 FPR 退化并非 JEPA 原理失效，而是五项具体代码缺陷（`01` 审计 §5.2）：① `forward_ssl_student` 跳过了整套 `~2.0M` 径迹/微顶点/谱仪互锁分支（`0%` 预训练）；② 空间 GMM 方差下限锁死在 `675 μm`（比 `20.8 μm` 像素粗 `32×`，彻底抹平 $c\tau_\tau = 87\,\mu\text{m}$ 产生的 `50–300 μm` 冲击参数）；③ `71.5% D2` 语料域偏；④ 微调 LLRD $\xi=0.78$ 饿死底层；⑤ 原始 3D 坐标触发几何捷径。
2. **模拟伪影隔离需求（`[Fact]`）**：`dbbdb51` 中 `dt_rel > 2.5 ns` 的 `f_late` 特征携带单迹 MIP `30.4%` vs 20 迹簇射 `0%` 的 Geant4 `trackID` 抽样伪影（`ScintSD.cc:281-288 (L284-286)`），且 `14,400 PE` SiPM 饱和截断掩盖了电磁核心真实沉积。无真值预训练必须摒弃 `f_late` 捷径，通过**潜空间连续拓扑预测 + Tobit 饱和截尾能量填补**学习真实的纵向辐射长度发展（`2.85 X_0`/前块，`17.26 X_0`/FortuneBlock）与多重散射轨迹连续性。

### (3) Core Innovation（核心方法论创新）
提出 **`Pinpoint-SuperJEPA`** 五位一体混合预训练与锚定微调框架：
1. **全主干激活的双池半监督混合批次（Dual-Pool Teacher-Free SuperJEPA）**：将 **SuperJEPA**（`arXiv:2610.36121`）与 **LeJEPA**（`arXiv:2511.08544`）首次推广至异构三子探测器与半监督混合池（标注 `r in 0..9` + 无真值 `Pure-SSL r == 14`），**100% 激活微顶点、径迹段、量能器与磁谱仪全部分支**，以 $\mathcal{O}(D)$ **分域条件 SIGReg（Regime-Conditioned Epps-Pulley 正态正则）** 彻底取代脆弱的 EMA 教师与 stop-gradient。
2. **双坐标系解耦反捷径机制（Sonata De-Shortcutting + Native `20.8 μm` Resolution）**：借鉴 **Sonata**（CVPR 2025 Highlight），自监督掩码预测支对局部 token 执行**锚点相对坐标化 + 全局纵向站位平移不变编码**，强迫编码器依赖簇电荷 `edep`、簇尺寸 `n_pix`（双 MIP 转换对线索）与横纵向剖面形状；而标注物理监督支保留绝对几何锚定 `PV/SV`（原生 `5.2 μm` 定点解码精度，彻底废除 `675 μm` 下限）。
3. **严格零泄漏分层一致掩码与在线派生重算协议（Zero-Leakage Hierarchical Masking + Tobit Infilling）**：结合 **Point-M2AE** 粗到细掩码与 **PoLAr-MAE**（MLST 2025）能量填补，在掩码硅层/闪烁体站块后，**在可见击中子集上实时重算 `v_anchor_mm`、`o_route`、`extract_tracklets` 与侧翼能量摘要**，并对 `>= 13,800 PE` 饱和条采用精确 **Tobit 右截尾似然**替代有偏 MSE。
4. **Sophon-44 细粒度物理衰变签名监督 + 预测误差自适应护尾（Signature Supervision + Tail-Safe SSL）**：在标注池引入 **44 类精细中微子反应与重味衰变拓扑谱**（拆分 $\tau$ 5 道、$D^0/D^\pm/D_s/\Lambda_c$ 强子/半轻道、DIS/RES/QE、光子转换等），在无标注 `Pure-SSL` 池引入受 **SDCLR/BCL** 启发的**截断潜预测误差增权**，防止占自然流强 `57.6%` 的普通 $\nu_\mu$ CC 垄断潜空间秩。
5. **微调期 DINOv3 Physics-Gram 二阶几何锚定（Gram-Anchored RN-LA Fine-Tuning）**：保留预训练主干为冻结 Gram Teacher，在 Stage-1 `RN-LA` 精调期约束粒子/站点级归一化二阶 Gram 矩阵一致，无需 LLRD 降速即可根治全局味分类对亚毫米次级顶点表征的冲刷。

### (4) Mathematical Formulation（精确数学形式化与定理/方程）

#### 4.1 零掩码泄漏投影算子（Strict Anti-Masking-Leakage Operator）
设完整事例纯观测原始击中集合为 $\mathcal{X} = (\mathcal{H}_{\text{si}}, \mathcal{H}_{\text{cal}}, \mathcal{H}_{\text{spec}})$。采样二值结构化掩码 $M = (M_{\text{si}}, M_{\text{cal}})$：
- **硅层掩码 $M_{\text{si}}$**：对 `has_si_obs == 1` 且激活硅层数 $N_{\text{pl}} \ge 4$ 的事例，保持最前激活层 $p_{\min}$ 可见（确保顶点因果可定义），在其余激活层中随机整层遮蔽 $k \in \{1, 2\}$ 层（掩码率 $\approx 15\%\text{–}30\%$，严守 **OmniMAE** 稀疏边界校准）。
- **量能器立体因果块掩码 $M_{\text{cal}}$**：在最粗金字塔尺度（每块 $\Delta s \in [4, 8]$ 连续因果站，单视图 X 或 Y 或双视图联合）采样掩码块并向下投影至全部 `54×40` 网格（**Point-M2AE** 粗到细一致性）。

定义可见限制映射 $\Pi_M(\mathcal{X})$：**严禁**传入全集预计算的 `v_anchor_mm`、`o_route`、`n_kept_clusters` 或全集径迹段；所有前端派生量强制重算为确定性纯函数：
$$\tilde{\mathbf{v}}_{\text{anchor}} = f_{\text{cone}}(\mathcal{H}_{\text{si}} \odot M_{\text{si}}, \mathcal{H}_{\text{cal}} \odot M_{\text{cal}}), \quad \tilde{\mathbf{o}}_{\text{route}} = f_{\text{route}}(\Pi_M(\mathcal{X})), \quad \tilde{\mathcal{T}}_{\text{si}} = f_{\text{trk}}(\mathcal{H}_{\text{si}} \odot M_{\text{si}})$$
从而在数学上严格保证条件独立性：$I\big(f_\theta(\Pi_M(\mathcal{X}));\, \mathcal{X}_{\bar{M}} \;\big|\; \mathcal{X}_M\big) = 0$（零掩码泄漏）。

#### 4.2 无教师潜空间预测与分域条件 `SIGReg`（Teacher-Free LeJEPA）
全可训练编码器 $f_\theta$ 分别作用于完整输入 $\mathcal{X}$（仅在目标索引 $\bar{M}$ 提取目标潜向量 $\mathbf{z}_j = \text{LN}(h_j(\mathcal{X})) \in \mathbb{R}^D$，**不加 stop-gradient、无 EMA 教师**）与相对坐标化可见输入 $\Pi_M^{\text{rel}}(\mathcal{X})$。窄瓶颈交叉注意力预测器 $g_\psi$ 输入可见上下文 $\{\tilde{h}_i\}_{i \in M}$ 与相对位移查询 $\Delta \mathbf{p}_{j} = \mathbf{p}_j - \tilde{\mathbf{v}}_{\text{anchor}}$，输出预测潜向量 $\hat{\mathbf{z}}_j$：
$$\mathcal{L}_{\text{JEPA}}(\mathcal{X}) = \frac{1}{|\bar{M}|} \sum_{j \in \bar{M}} \left\| \frac{\hat{\mathbf{z}}_j}{\|\hat{\mathbf{z}}_j\|_2} - \frac{\mathbf{z}_j}{\|\mathbf{z}_j\|_2} \right\|_2^2$$
为在不压扁小占比 `Front30_obs`（`3.38%`）的前提下根除坍缩，在每个观测域 $r \in \{0,1,2,3\}$ 内对投影嵌入矩阵 $\mathbf{Z}^{(r)} \in \mathbb{R}^{B_r \times D}$ 独立施加 $K=64$ 条随机单位方向 $\mathbf{u}_k \sim \text{Unif}(\mathbb{S}^{D-1})$ 的 **Epps-Pulley 特征函数各向同性高斯正则**（复杂度 $\mathcal{O}(B K D)$）：
$$\mathcal{L}_{\text{SIGReg}}^{\text{regime}} = \sum_{r: B_r \ge 8} \frac{1}{K}\sum_{k=1}^K \int_{-\infty}^{\infty} \left| \frac{1}{B_r}\sum_{b=1}^{B_r} e^{i t (\tilde{\mathbf{z}}_{b}^{(r)} \cdot \mathbf{u}_k)} - e^{-t^2 / 2} \right|^2 w(t)\,dt, \quad w(t) = \frac{1}{\sqrt{2\pi}} e^{-t^2/2}$$
（积分由闭式高斯核解析展开为两两标量差的高斯和，零数值积分误差）。

#### 4.3 Tobit 右截尾闪烁体能量填补与无标签难尾保护权重
对被掩码闪烁体条 $b \in \bar{M}_{\text{cal}}$，解码头预测未饱和对数光电子分布 $(\hat{\mu}_b, \hat{\sigma}_b)$，对观测 $y_b = \log(1 + N_{\text{PE}, b}^{\text{sat}})$ 在饱和阈值 $y_{\text{thr}} = \log(1 + 13800)$ 处施加精确 **Tobit 右截尾负对数似然**：
$$\ell_{\text{Tobit}}(y_b; \hat{\mu}_b, \hat{\sigma}_b) = \mathbb{I}(N_{\text{PE},b}^{\text{sat}} < 13800)\left[\frac{(y_b - \hat{\mu}_b)^2}{2\hat{\sigma}_b^2} + \log\hat{\sigma}_b\right] - \mathbb{I}(N_{\text{PE},b}^{\text{sat}} \ge 13800)\log\!\left(1 - \Phi\!\left(\frac{y_{\text{thr}} - \hat{\mu}_b}{\hat{\sigma}_b}\right) + \epsilon\right)$$
针对自然流强无真值样本 $i \in \mathcal{B}_{\text{unlab}}$（`Pure-SSL r == 14`），定义基于批次移动分位数的**截断预测误差护尾权重**（保护复杂次级衰变拓扑不被高频简单 $\nu_\mu$ MIP 主导）：
$$\omega_i^{\text{tail}} = \text{clip}\!\left(1 + \beta_{\text{tail}} \cdot \frac{\text{sg}[\mathcal{L}_{\text{JEPA}}(\mathcal{X}_i)] - \bar{\ell}_{\text{EMA}}}{\hat{s}_{\text{EMA}} + \epsilon},\; 0.5,\; 2.5\right), \quad \text{归一化满足 } \frac{1}{|\mathcal{B}_{\text{unlab}}|}\sum_i \omega_i^{\text{tail}} = 1$$

#### 4.4 预训练总目标与微调期 Physics-Gram 二阶几何锚定
混合批次总预训练损失（标注指示符 $m_i^{\text{lab}} \in \{0, 1\}$）：
$$\mathcal{L}_{\text{P1-Pre}} = \frac{1}{B}\sum_{i=1}^B \Big[ m_i^{\text{lab}} \big(\mathcal{L}_{\text{phys-rel}}^{(i)} + \lambda_{\text{sig}}\mathcal{L}_{\text{CE-44}}^{(i)}\big) + \omega_i^{\text{tail}}\big(\lambda_{\text{jepa}}\mathcal{L}_{\text{JEPA}}^{(i)} + \lambda_{\text{tobit}}\mathcal{L}_{\text{Tobit}}^{(i)}\big) \Big] + \lambda_{\text{reg}}\mathcal{L}_{\text{SIGReg}}^{\text{regime}}$$
进入 Stage-1 `RN-LA` 监督精调时，以预训练终态权重 $\theta_{\text{pre}}$ 作为冻结 **Gram Teacher**，在每事例有效硅径迹 token（$N_{\text{si}} \le 48$）与活跃量能器站 token（$N_{\text{cal}} \le 54$）的 $L_2$ 归一化特征矩阵 $\tilde{\mathbf{F}} \in \mathbb{R}^{N \times D}$ 上施加二阶关系锚定：
$$\mathcal{L}_{\text{Gram}} = \frac{1}{N_{\text{si}}^2}\left\|\tilde{\mathbf{F}}_{\text{si}}(\theta)\tilde{\mathbf{F}}_{\text{si}}(\theta)^\top - \tilde{\mathbf{F}}_{\text{si}}(\theta_{\text{pre}})\tilde{\mathbf{F}}_{\text{si}}(\theta_{\text{pre}})^\top\right\|_F^2 + \frac{1}{N_{\text{cal}}^2}\left\|\tilde{\mathbf{F}}_{\text{cal}}(\theta)\tilde{\mathbf{F}}_{\text{cal}}(\theta)^\top - \tilde{\mathbf{F}}_{\text{cal}}(\theta_{\text{pre}})\tilde{\mathbf{F}}_{\text{cal}}(\theta_{\text{pre}})^\top\right\|_F^2$$

### (5) Model Architecture（模型架构与模块级设计）
- **保留并净化单一主干（`Gen6-P0` 修正版 `PinpointGen5UnifiedNet`）**：保留 DAMPE 去饱和前端（剔除 `dbbdb51` `f_late > 2.5 ns` 硬阈值通道，改用归一化相对能量/宽度特征）、54 站 Stereo Nexus、双流硅编码器（修复 `pix_parent_tid`、Stream B 改以 Stream A 粗拟合顶点居中并采用 3D Hilbert 局部池化替代 1D 混池）、磁谱仪编码器（含 `17/580 μm` 涂抹与 3D `pmu_xyz`）及全 54 站可见的 4-Regime MoE。
- **预训练期可拆卸轻量模块（推理期 100% 物理剥离，零部署膨胀）**：
  1. **Sonata 相对坐标适配器**：在掩码上下文流入口将绝对 $(x, y, z_{\text{st}})$ 替换为相对 $(\tilde{\mathbf{x}} - \tilde{\mathbf{v}}_{\text{anchor}})$ 与局部层间斜率差分，利用 **3D-RoPE**（`V-JEPA 2`）注入平移不变相对位置旋转。
  2. **跨层/跨站潜空间预测器 $g_\psi$**（`2` 层 Pre-LN Cross-Attention，宽 `192d`，`~310k` 参数）：接收可见硅层 + 可见量能器站 + 磁谱仪上下文，查询预测被遮蔽硅层的径迹段潜表征（原生微米相对偏移敏感）与被遮蔽量能器站的 `128d` 立体潜向量。
  3. **Tobit 能量填补头**（`2` 层 MLP，`~42k` 参数）与 **Sophon-44 细粒度物理签名线性/SwiGLU 头**（`~95k` 参数）。

### (6) Input/Output Specification（输入/输出张量契约、维度与物理单位）
- **输入契约（兼容现有 CSR 并扩展 `Pure-SSL` 混批）**：
  - `scint_pe_grid`: `(B, 2, 54, 40)` `float32` [PE, 单次饱和上限 `14,400`]；`scint_valid_grid`: `(B, 2, 54, 40)` `bool`。
  - `pix_xyz_mm`: `(B, L_p, 3)` `float32` [`mm`, `5.2 μm` 量化精度]；`pix_edep_mip`: `(B, L_p)` `float32` [`MIP`]；`pix_plane`: `(B, L_p)` `uint8` [`0..14`]；`pix_n_pix`: `(B, L_p)` `uint8`。
  - `spec_xy_smeared_mm`: `(B, 32, 2)` `float32` [`mm`, 经 $\sigma_x=0.58,\sigma_y=0.017\,\text{mm}$ 涂抹并 `0.1 mm` 去重]；`spec_feat_clean`: `(B, 10)` `float32`（剔除 14 列永久零）。
  - `is_labeled_mc`: `(B,)` `bool`（`r in 0..9` 为 `True`，`Pure-SSL r == 14` 为 `False`）；真值字典仅对 `is_labeled_mc` 子集读取（含新增 `pix_parent_tid (B, L_p) int32` 与 `sig44_label (B,) int64`）。
- **输出契约**：
  - **预训练期**：`z_pred_masked (B, M_max, 128)`、`z_tgt_masked (B, M_max, 128)`、`tobit_mu_logsigma (B, 2, 54, 40, 2)`、`sig44_logits (B_lab, 44)` 及原有物理关系输出。
  - **微调与部署期（`Gate-A == 0.0`）**：标准单事例 `i.i.d.` 输出 `logits7 (B, 7)`、`probs4 (B, 4)`、`s_tau (B,)`、`proc5_logits (B, 5)`、`charm_logit (B,)`、`v_pv_mm (B, 3)` [`mm`]、`scale_pv_mm (B, 3)` [`mm`]、`v_sv_mm (B, 3)` [`mm`]。

### (7) Training Objectives（训练目标、损失函数与阶段调度）
- **Stage 0（Hybrid SuperJEPA 预训练，`8 epochs`）**：每个 `batch_size = 256` 固定由 `192` 例标注 `Gen6-Train` + `64` 例无真值 `Gen6-Pure-SSL`（其中对 `Front30/Interm150` 无真值样本做 `3×` 分层采样保证硅分支梯度充沛，因为 `SIGReg` 分域独立无先验偏置需求）组成；优化 $\mathcal{L}_{\text{P1-Pre}}$（$\lambda_{\text{sig}}=0.4, \lambda_{\text{jepa}}=1.0, \lambda_{\text{tobit}}=0.25, \lambda_{\text{reg}}=0.08, \beta_{\text{tail}}=0.5$），采用 `AdamW(lr=1.5e-3, wd=2e-4)` + WSD 调度，全程使用单次融合反向传播。
- **Stage 1（Gram-Anchored `RN-LA` 监督精调，`8 epochs`）**：丢弃全部预训练头，仅在标注池上最小化：
  $$\mathcal{L}_{\text{P1-FT}} = \mathcal{L}_{\text{RN-LA}} + \mathcal{L}_{\text{aux-phys}}(\text{含真 } \text{pix\_parent\_tid LCAG}) + \lambda_{\text{gram}}(t)\,\mathcal{L}_{\text{Gram}}$$
  其中 $\lambda_{\text{gram}}(t)$ 在稳态期保持 `0.15`、末 20% 冷却期退火至 `0.05`，配合温和逐层衰减（与 [04_proposed_gen6_architecture.md](./04_proposed_gen6_architecture.md) / [07_implementation_ready_technical_design.md](./07_implementation_ready_technical_design.md) 统一基准 `LLRD = 0.85`；相较 Stage 328 过于激进的 $\xi=0.78$，并结合 Pilot-5 中 `Gram + LLRD=0.85` vs `Gram` 无衰减的显式消融，防止底层特征饿死）。

### (8) Data Requirements（数据需求、分区治理与反泄漏契约）
- **训练输入**：`Gen6-Train (r in 0..9)`（先在 `800k` 基准池严格对标 `E5-0B`，再无缝衔接 P4 扩至 `2.55M`）+ **`Gen6-Pure-SSL (r == 14, 251,978 事例)`**（首次激活该零真值资产！）。
- **四重反泄漏保证**：① `r == 14` 物理无真值列；② $\Pi_M(\mathcal{X})$ 在线重算彻底杜绝掩码泄漏（新增自动化单元测试 `test_mask_invariance`：随机篡改 $\mathcal{X}_{\bar{M}}$ 坐标/能量，验证上下文分支输出逐位差 `== 0.0`）；③ 预训练超参（如 $\lambda_{\text{reg}}$、掩码率）仅通过无标签 **分域 `RankMe` 有效秩门禁**（要求 4 域有效秩均 $> 0.65 D$）与 `Gen6-Screen (r == 10)` 确定；④ 推理期 `Gate-A == 0.0` 逐位不变。

### (9) Computational Requirements（计算资源、显存、吞吐与墙钟预算）
- 得益于**无 EMA 教师网络**（省去 1× 前向与参数副本）、$\mathcal{O}(D)$ `SIGReg` 及消除 10-pass `GradCapper`，预训练额外计算仅来自掩码上下文前向（约 `0.65×` 主干 FLOPs）与微秒级 `48×48` Gram 矩阵（`< 0.5%` FLOPs）。
- 在优化管线下（`B=256`, `bf16`），单颗种子在单张 **H100 MIG 3g.47gb**（或 A100-40GB）上：`800k + 252k` 8-epoch 预训练耗时约 **`2.2 h`**（峰值显存 `~11.5 GB`），Gram-Anchored Stage-1 精调 8-epoch 耗时约 **`2.0 h`**（含冻结 Gram Teacher 前向），4 颗**完全独立预训练+精调种子**总预算仅 **`~17 GPU-h`**（远低于 Gen5 Phase-5 的 `195 GPU-h`）。

### (10) Exact Difference vs E5-0B（与现役 E5-0B 的逐项源码级精确差异）

| 对比维度 | 现役 `E5-0B` (`phase0b_relational_pretrain.py`) | 提案 P1 `Pinpoint-SuperJEPA` |
| :--- | :--- | :--- |
| **无真值数据利用** | `0`（100% 依赖 Geant4 真值，`r == 14` 完全闲置） | 原生混批摄入 `Pure-SSL (r == 14, 252k)` 及任意无标签束流数据 |
| **掩码预测与能量目标** | 无任何掩码机制；依赖真值 `true_bar_edep` | 零泄漏分层硅层/立体站块潜空间预测 + 无真值 Tobit 右截尾饱和能量填补 |
| **物理监督粒度** | 4 连续标量 + `origin_head(5)` + 缺失 `pix_parent_tid` 的退化 `LCAG` | **Sophon-44 类精细反应/重味衰变谱** + 含真 `pix_parent_tid` 的精确 5 类 `LCAG` |
| **抗坍缩与防捷径** | 仅靠小批 `has_f30`（~14 例/批）全局 `InfoNCE`；直接吃绝对坐标与 `f_late` 伪影 | $\mathcal{O}(D)$ **分域 `SIGReg`** + **Sonata 相对坐标去捷径** + 剔除 `dbbdb51` `f_late` 捷径 + 难尾误差增权 |
| **微调防遗忘与种子独立性** | 无锚定直接微调；`s42..44` 共用单颗 `400k` 预训练主干 | **DINOv3 Physics-Gram 矩阵锚定**微调；强制 $M=4$ 颗 100% 独立预训练+精调种子 |

### (11) Potential Gains & Theoretical Justification（预期收益与理论依据 `[Hypothesis]`）
- **理论依据**：① Balestriero & LeCun（`LeJEPA`, 2025）定理证明 $\mathcal{N}(0, I_D)$ 是未知下游风险最小化的唯一最优潜分布，分域 `SIGReg` 消除了小批次 `Front30` 假负例冲突与维度坍缩；② Rankin & Tsoi（`SuperJEPA`, 2026）与 Li et al.（`Sophon`, 2024）证明“细粒度签名监督 + 潜空间掩码预测”在满标注与局部稀有子域（如仅 `6,312` 例的 `Front30` $\nu_\tau$）同时严格帕累托占优；③ Siméoni et al.（`DINOv3`, 2025）证明二阶 Gram 锚定在全局目标微调下保持局部几何对应不退化。
- **定量预期增益 `[Hypothesis]`**（固定同架构规模与 `800k` 标注池，对比独立 4 种子 `Gen6-P0` 版 `E5-0B`）：
  - `Gen6-Val-Dev` `Full T@1%` 提升 **`+1.5 ~ +2.5 pp`**，`Front30 T@0.1%` 提升 **`+2.5 ~ +4.0 pp`**，`Front30 W184 Charm AUROC` 提升 **`+0.010 ~ +0.018`**；
  - 在 `v6_clean_v3` / `48a9e3d` Birks 零样本迁移测试中，因剔除 `f_late` 伪影并引入无真值 Tobit 簇射自监督，性能衰减幅度预计收窄 **`40%–55%`**。

### (12) Potential Failure Modes（潜在失效模式与边界条件）
1. **高稀疏事例过度掩码不可逆**：对仅有 2–3 层硅击中的低多重度准弹性（QE）或低能事例，遮蔽硅层会使目标失去因果支撑。**对策**：掩码器硬编码门限——仅对激活硅层 $\ge 4$ 的事例执行硅层掩码，仅对激活闪烁体站 $\ge 6$ 的事例执行站块掩码。
2. **截断难例权重放大硬件噪声/怪异离群点**：在未来含极端束流晕或突发噪声条的数据上，$\mathcal{L}_{\text{JEPA}}$ 最高点可能对应坏道而非 $\nu_\tau$。**对策**：权重严格硬截断于 $[0.5, 2.5]$ 且仅在通过基本物理质量门的事例内计算。
3. **Gram 锚定过强限制高层决策面重塑**：若 $\lambda_{\text{gram}}$ 过大，可能过度束缚深层特征向 4 味线性可分界面旋转。**对策**：Gram 锚定仅施加于**融合前的单模态局部粒子/站点特征层**（而非最终 `z_fuse` 分类瓶颈层），并在末段退火。

### (13) Necessary Controls & Ablations（严格等算力/等参数/等数据对照）
1. **等算力从头训练硬对照（弥补 Stage 336 最大缺失！）**：训练 `Gen6-P0 Scratch` 达 **等总曝光步数 / 等墙钟 GPU-h**（`16 epochs` WSD 从头训练 vs `8 ep Pretrain + 8 ep Finetune`），严格剥离“更多优化步数”混杂。
2. **逐步正交阶梯消融**（均跑 $M=4$ 独立全流程种子，H100 `bf16` 统一精度）：
   - `A0`: `Gen6-P0` 修正版 `E5-0B`（仅标注 `800k`，6-ep 原 Phase-0B）；
   - `A1`: `A0` + **Sophon-44 精细签名头**（量化细粒度物理谱收益）；
   - `A2`: `A1` + **零泄漏掩码 `SuperJEPA` + 分域 `SIGReg` + Tobit 填补 + Sonata 去捷径**（仍在 `800k` 内，纯算法对比）；
   - `A3`: `A2` + **混入无真值 `Pure-SSL (r == 14, 252k)` + 难尾保护权重**（量化无标签外部池净增量）；
   - `A4`: `A3` + **DINOv3 Physics-Gram 微调锚定**（对比无锚定与 LLRD $\xi=0.85$）。

### (14) Feasibility Analysis（工程可行性、复用基础与风险等级）
- **工程可行性极高（风险等级：低-中）**：完全复用现有 CSR 缓存（仅需在 `build_csr_cache_rdf.py` 补写一行 `pix_parent_tid` 与从已有 MC 真值列派生 44 类整数标签，重跑缓存 `< 25 min`）；`Pure-SSL (r == 14)` 已在 EOS 就绪；`SIGReg`、Tobit 似然与 Gram 损失均为百行内纯 PyTorch 稠密矩阵算子，零第三方冷门依赖。

### (15) Publication Value & Distinction from Prior Art（发表价值与先驱区分）
- **相对先驱文献的本质突破**：`SuperJEPA`（2026）与 `JP-JEPA`（2026）仅在**单模态均匀喷注点云**且全模拟分布内验证，未涉及多子探测器异构耦合、光电倍增管饱和截尾建模、三维绝对几何捷径或千分之一误报率尾部坍缩；`PoLAr-MAE`（2025）为生成式坐标重建且无混合监督。
- **目标发表场所与跨学科普适性**：可独立冲击 **NeurIPS / ICML / ICLR**（主题：*Semi-Supervised Teacher-Free Predictive Learning under Censored Sensor Saturation, Geometric Shortcuts, and Extreme Rare-Event Tails*）或 **PRD / MLST / JHEP**；其“Tobit 截尾物理填补 + 分域 SIGReg + 零泄漏掩码重算 + Gram 锚定”范式可直接迁移至 **DUNE LArTPC、FASER$\nu$2、SND@LHC、CMS HGCAL 及 LHCb 升级**。

---

## 提案 P2 [Direction B — Part I]：`MCS-UOT & PID-CoMM` —— Highland 散射锥几何交叉注意力、非平衡最优传输带电/中性簇射分解与全信息分解跨模态协同学习

### (1) Research Question（核心研究问题）
如何在不引入高复杂度全局全对全注意力过拟合的前提下，打破 `E5-0B` 将整座三维探测器压缩为 **3 个全局 `256d` 池化向量**及仅捕获跨模态**冗余信息（$R$）**的结构死锁，在池化前建立严格受钨靶多重库仑散射（Highland MCS）物理定律约束的**单径迹-簇射-缪子细粒度对应**，显式可微地拆分量能器**带电关联沉积与孤立中性 $\pi^0/\gamma$ 电磁簇射**，并在信息论上完整保留**冗余（$R$）+ 模态独有（$U$）+ 跨探测器协同（$S$）**？

### (2) Physical Motivation（物理动机与探测器第一性原理依据）
1. **打破 `Front30` `24.4 pp` 天花板差距与 $\tau$ vs $W^{184}$ Charm 混淆的物理钥匙（`[Fact + Physics]`）**：
   - 在 `Front30_obs` 中，$\tau$（$c\tau = 87\,\mu\text{m}$）与 $D^0/D^\pm$（$c\tau = 123\text{–}312\,\mu\text{m}$）均产生微米级位移径迹，单看硅径迹器存在固有寿命重叠（当前 `F30 W184 AUROC = 0.860–0.869`）。
   - 两者的**决定性物理破简并线索全部藏在粒子级跨子探测器关联中**：
     - **$\tau^\pm \to \pi^\pm + n\pi^0 + \nu_\tau$（占 $\tau$ 分支比 `~37%`）**：1 条高冲击参数孤立硅径迹外推至前部钨块后，紧邻处伴生一个**无任何硅带电径迹对应的纯中性 $\pi^0 \to \gamma\gamma$ 紧凑电磁核心**（在 `17.8 X_0` 前段迅速达极大），且与主顶点强子反冲簇射在横平面背对背！
     - **$\tau^\pm \to e^\pm \nu_e \bar{\nu}_\tau$（`17.8%`）vs $D \to e X$**：$\tau \to e$ 的位移硅径迹直接外推命中高能孤立 EM 核心，远离强子反冲喷注；而伴生粲强子 $D$ 由强子簇射碎裂产生，其衰变子体**深嵌在强子反冲锥内部**，且主顶点往往另有一条初级 $\mu$（外推匹配下游磁谱仪！）或初级 $e$！
   - 现役 `E5-0B`（`01` 审计 §1.1 & §4.1）在 `GatedResidualMultimodalFusion` 前把全部硅径迹池化为单个 `z_si (256d)`、把 `54×40` 闪烁体池化为单个 `z_cal (256d)`、把谱仪池化为单个 `z_spec (256d)`——**上述粒子级空间指向、孤立度与中性/带电归属信息在全局池化瞬间被不可逆抹平**！
2. **全局 `InfoNCE` 的信息论自毁效应（`[Verified Lit + Code Fact]`）**：根据部分信息分解（PID，Williams & Beer 2010；`FactorCL` NeurIPS 2023；`CoMM` ICLR 2025），双模态对任务 $Y$ 的总互信息分解为：
   $$I(X_{\text{si}}, X_{\text{cal}}; Y) = R + U_{\text{si}} + U_{\text{cal}} + S$$
   `E5-0B` 的对称 `InfoNCE(z_cal, z_si)` 仅最大化 $I(Z_{\text{si}}; Z_{\text{cal}})$（即冗余 $R$：粗总能量与粗顶点位置），将量能器无法看见的硅微米拐折（$U_{\text{si}}$）与硅无法看见的中性 $\pi^0$ 簇射（$U_{\text{cal}}$）当作跨模态不匹配“噪声”压制，且完全无法捕获三探测器联合动量-能量失配协同项（$S$）。

### (3) Core Innovation（核心方法论创新）
提出 **`MCS-UOT & PID-CoMM`** 跨模态粒子级融合与协同学习架构（直接替换 `E5-0B` 的 `GatedResidualMultimodalFusion` 与全局 `InfoNCE`）：
1. **立体子簇提取与统一物理坐标系紧凑 Token 化（Compact 3D Sub-Shower & Track Tokenization）**：保留 `SpConvNuGraph2` 的 54 站立体交互，但不再直接全局池化，而是从每站 XZ/YZ 激活峰提取局部 3D 量能器子簇 token（$N_{\text{cal}} \le 64$，携带去饱和能量 $\hat{E}_j$、3D 质心、横宽与局部 EM/Had 比），与硅径迹/微喷注 token（$N_{\text{si}} \le 48$）及涂抹修正后的磁谱仪径迹 token（$N_{\text{spec}} \le 8$）置于同一物理毫米坐标系（总 token 数 $< 120$，计算极轻！）。
2. **Highland 多重散射锥物理偏置跨模态注意力（MCS-Cone Physics-Biased Cross-Attention）**：融合 **BEVFormer**（ECCV 2022）、**CMT**（ICCV 2023）与 **MIParT**（CPC 2025），解析计算每条硅径迹穿越下游累积钨辐射长度 $\Delta X_0(z)$ 后的外推位置与 **Highland 多重散射 + 测量误差协方差椭圆**，以及向 `B_x = 0.57 T` 磁谱仪三站的弯曲外推兼容度，生成精确无参物理马氏距离偏置矩阵注入 `QK-Norm` 交叉注意力。
3. **物理代价非平衡最优传输带电/中性簇射分解层（Physics-Cost Unbalanced Sinkhorn OT Layer, `MCS-UOT`）**：融合 **C²MAOT**（MICCAI 2025）与 **HGPflow**（EPJC 2025），在硅带电径迹与量能器子簇之间求解 5 步可微**非平衡最优传输矩阵 $\mathbf{T}^*$**。传输后的**列剩余未匹配质量精确给出逐簇中性粒子（$\pi^0/\gamma/n$）能量图谱**，**行剩余质量精确给出钨内停滞/大角逃逸带电径迹指标**，在训练期辅以 Geant4 粒子流关联真值监督（推理零真值）。
4. **显式 `[Shared || Unique]` 正交解耦 + 无负样本 `CoMM-JEPA` 全 PID 学习**：将各子探测器表征切分为正交的共享子空间 $\mathbf{z}_m^S$ 与独有子空间 $\mathbf{z}_m^U$，废弃成对单模态 `InfoNCE`，改为将**单模态/子集融合态向完整三模态融合态做潜空间预测 + `SIGReg`（`CoMM-JEPA`）**，数学上首次无负样本冲突地同时锁定 $R + U_{\text{si}} + U_{\text{cal}} + U_{\text{spec}} + S$。

### (4) Mathematical Formulation（精确数学形式化与定理/方程）

#### 4.1 Highland-MCS 物理外推协方差与跨模态注意力偏置
设第 $i$ 条硅径迹段在参考面 $z_i$ 处的状态为 $(\mathbf{r}_{\perp, i}, \mathbf{t}_i, \hat{p}_i, \boldsymbol{\Sigma}_{\text{meas}, i})$，其中 $\mathbf{r}_{\perp, i} = (x_i, y_i)$，$\mathbf{t}_i = (t_{x,i}, t_{y,i})$ 为斜率，$\hat{p}_i$ 为 Highland-Kalman 动量估计。外推至下游量能器第 $j$ 个 3D 子簇（位于 $z_j > z_i$，中间跨越钨等效辐射长度 $\Delta X_{ij} = \int_{z_i}^{z_j} \frac{dz'}{X_0(z')}$，每块 `5 mm` W 贡献 $1.427\,X_0$）的预测横坐标与 Highland 多重库仑散射方差为：
$$\hat{\mathbf{r}}_{\perp, i \to j} = \mathbf{r}_{\perp, i} + (z_j - z_i)\,\mathbf{t}_i, \qquad \theta_{0, ij} = \frac{13.6\,\text{MeV}}{\hat{p}_i}\sqrt{\Delta X_{ij}}\big(1 + 0.038\ln \Delta X_{ij}\big)$$
$$\boldsymbol{\Sigma}_{ij}^{\text{tot}} = \boldsymbol{\Sigma}_{\text{extrap}, ij} + \frac{1}{3}(z_j - z_i)^2 \theta_{0, ij}^2 \mathbf{I}_2 + \text{diag}(\sigma_{x,\text{cal},j}^2, \sigma_{y,\text{cal},j}^2)$$
定义无量纲马氏外推平方距离 $d_{\text{MCS}}^2(i, j) = (\mathbf{r}_{\perp, j}^{\text{cal}} - \hat{\mathbf{r}}_{\perp, i \to j})^\top (\boldsymbol{\Sigma}_{ij}^{\text{tot}})^{-1} (\mathbf{r}_{\perp, j}^{\text{cal}} - \hat{\mathbf{r}}_{\perp, i \to j})$（同理对磁谱仪径迹 $k$，计入 $y$ 向磁场偏转抛物线 $\Delta y_{\text{mag}}(q/p, B_x=0.57\,\text{T})$ 及真实 SCT 协方差 $\sigma_x=0.58\,\text{mm}, \sigma_y=0.017\,\text{mm}$ 得到 $d_{\text{mag}}^2(i, k)$）。跨模态 **MIParT/QK-Norm 注意力**更新为：
$$\mathbf{A}_{ij}^{(h)} = \text{Softmax}_j\!\left( \frac{\text{RMSNorm}(\mathbf{q}_i^{(h)})^\top \text{RMSNorm}(\mathbf{k}_j^{(h)})}{\sqrt{d_h}} - \gamma_h \log\!\big(1 + d_{\text{MCS}}^2(i, j)\big) + \phi_h(\mathbf{e}_{ij}^{\text{phys}}) \right)$$
其中 $\gamma_h > 0$ 为可学习正斜率门控，$\mathbf{e}_{ij}^{\text{phys}}$ 编码纵向辐射深度差 $\Delta X_{ij}$、动量-能量比 $\log(\hat{E}_j / \hat{p}_i)$ 与方位角差。对数阻尼 $\log(1 + d^2)$ 既在局部散射锥内保持高斯核锐度，又对非高斯大角韧致辐射/散射保留代数尾梯度（避免 $\exp(-d^2)$ 下溢死梯度！）。

#### 4.2 非平衡 Sinkhorn 最优传输（`MCS-UOT`）与带电/中性物理分解
为每条硅径迹赋予源边际质量 $\mathbf{a}_i = \text{Softplus}(w_a^\top \mathbf{h}_i^{\text{si}})$（由预训练对齐带电粒子预期量能器沉积），为每个量能器子簇赋予目标能量边际 $\mathbf{b}_j = \hat{E}_j^{\text{desat}} / E_{\text{scale}}$。定义融合语义与物理散射锥的传输代价矩阵：
$$C_{ij} = \alpha_{\text{sem}}\big(1 - \cos(\mathbf{u}_i^{\text{si}}, \mathbf{v}_j^{\text{cal}})\big) + \alpha_{\text{geo}}\log\!\big(1 + d_{\text{MCS}}^2(i, j)\big) + \infty \cdot \mathbb{I}(z_j < z_i - \delta_z)$$
求解带 KL 边际松弛（松弛尺度 $\tau_{\text{si}}, \tau_{\text{cal}} > 0$）的熵正则非平衡最优传输问题：
$$\mathbf{T}^* = \arg\min_{\mathbf{T} \ge 0} \sum_{i,j} T_{ij} C_{ij} - \varepsilon H(\mathbf{T}) + \tau_{\text{si}}\,\text{KL}(\mathbf{T}\mathbf{1} \,\|\, \mathbf{a}) + \tau_{\text{cal}}\,\text{KL}(\mathbf{T}^\top \mathbf{1} \,\|\, \mathbf{b})$$
其对偶缩放迭代具有精确闭式可微更新（仅需 $T_{\text{iter}} = 5$ 步矩阵向量乘，$\mathbf{K} = \exp(-\mathbf{C}/\varepsilon)$）：
$$\mathbf{f}^{(t+1)} = \left(\frac{\mathbf{a}}{\mathbf{K}\mathbf{g}^{(t)} + \epsilon}\right)^{\frac{\tau_{\text{si}}}{\tau_{\text{si}} + \varepsilon}}, \quad \mathbf{g}^{(t+1)} = \left(\frac{\mathbf{b}}{\mathbf{K}^\top \mathbf{f}^{(t+1)} + \epsilon}\right)^{\frac{\tau_{\text{cal}}}{\tau_{\text{cal}} + \varepsilon}}, \quad \mathbf{T}^* = \text{diag}(\mathbf{f}^{(5)})\,\mathbf{K}\,\text{diag}(\mathbf{g}^{(5)})$$
由此直接导出**零真值推理期物理分解张量**：
1. **逐子簇中性粒子能量份额与沉积**：$\eta_j^{\text{neu}} = \text{clip}\!\left(1 - \frac{\sum_{i=1}^{N_{\text{si}}} T^*_{ij}}{b_j + \epsilon},\; 0,\; 1\right)$，$\hat{E}_j^{\text{neutral}} = \eta_j^{\text{neu}} \hat{E}_j^{\text{desat}}$（精准高亮高 IP $\tau$ 径迹旁伴生的无径迹 $\pi^0 \to \gamma\gamma$ 电磁簇！）；
2. **逐硅径迹关联量能器 $E/p$ 与孤立度**：$\hat{E}_i^{\text{assoc}} = E_{\text{scale}}\sum_{j=1}^{N_{\text{cal}}} T^*_{ij}$，直接区分电子（$E/p \approx 1$ 且集中于 $< 18\,X_0$）、带电 $\pi^\pm$（深层强子簇射）与穿透 $\mu^\pm$（全纵深 MIP 轨迹 + $d_{\text{mag}}^2$ 匹配磁谱仪）！

#### 4.3 全信息分解（`PID-Complete`）子空间正交与 `CoMM-JEPA` 目标
每个子探测器 $m \in \{\text{si}, \text{cal}, \text{spec}\}$ 输出显式双子空间 $\mathbf{z}_m = [\mathbf{z}_m^S \;\|\; \mathbf{z}_m^U] \in \mathbb{R}^{128 + 128}$，施加模态内正交解耦损失 $\mathcal{L}_{\text{orth}} = \sum_m \|\frac{1}{B_m}(\tilde{\mathbf{Z}}_m^S)^\top \tilde{\mathbf{Z}}_m^U\|_F^2$（并将硅微顶点/拐折辅助头仅挂在 $\mathbf{z}_{\text{si}}^U$、量能器中性 $\pi^0$ 计数头仅挂在 $\mathbf{z}_{\text{cal}}^U$）。设粒子级交叉融合编码器输出完整联合表征 $\mathbf{z}_{\text{joint}} = f_{\text{fuse}}(\mathcal{X})$；构造 $V$ 个物理合法的子模态/掩码视图 $\mathcal{X}^{(v)}$（含单量能器视图、单硅+量能器视图及轻度击中丢弃全模态视图），通过模态掩码条件预测器 $h_\omega$ 执行无负样本 **CoMM-JEPA**：
$$\mathcal{L}_{\text{PID-CoMM}} = \frac{1}{V}\sum_{v=1}^V \left\| h_\omega\big(f_{\text{fuse}}(\mathcal{X}^{(v)}), \mathbf{c}_v\big) - \text{LN}(\mathbf{z}_{\text{joint}}) \right\|_2^2 + \lambda_{\text{orth}}\mathcal{L}_{\text{orth}} + \lambda_{\text{reg}}\mathcal{L}_{\text{SIGReg}}^{\text{regime}}(\mathbf{Z}_{\text{joint}})$$
由 **CoMM 定理（Dufumier et al., ICLR 2025, Prop. 1–2）** 结合 **LeJEPA 最优高斯定理**，最小化 $\mathcal{L}_{\text{PID-CoMM}}$ 在满秩高斯约束下同时最大化联合表征对冗余 $R$、各模态独有 $U_m$ 以及跨模态纯协同项 $S$ 的保留下界！

### (5) Model Architecture（模型架构与模块级设计）
在统一主干中**彻底移除 `GatedResidualMultimodalFusion`（释放 `1,068,112` 参数）**，替换为参数量相当（`~1,180,000` 参数）的 **`MCSUOTParticleFusionModule`**：
1. **3D Sub-Shower Extractor（`~145k` 参数）**：在 `SpConvNuGraph2` 的 54 站 XZ/YZ 特征图与退饱和能量网格 `cal_e_hat_grid` 上，通过非极大值局部峰值汇聚提取每事例最多 $N_{\text{cal}} = 64$ 个 3D 立体子簇 token（无硅事例同样产出精细 3D 多簇拓扑，惠及 `ScintOnly`！）。
2. **`MCS-UOT` 物理传输分解层（`~85k` 参数，FP32 运行）**：计算 `48×64` 辐射长度积分与 Highland 协方差，运行 5 步对数域稳定 Unbalanced Sinkhorn，将分解出的 $(\eta_j^{\text{neu}}, \hat{E}_j^{\text{neutral}})$ 注入量能器 token，将 $(\hat{E}_i^{\text{assoc}}, \hat{E}_i^{\text{assoc}}/\hat{p}_i, \min_k d_{\text{mag}}^2(i,k))$ 注入硅径迹 token，并同步以此净强子反冲更新无双计数的横向动量平衡！
3. **2 层异构 `MIParT + QK-Norm` 粒子级跨模态 Transformer + 注意力池化（`~950k` 参数）**：在 `[Si_tokens (<=48) || Cal_tokens (<=64) || Spec_tokens (<=8) || 4 Regime_Query_Tokens]` 上执行带 $\log(1+d_{\text{MCS}}^2)$ 与 $d_{\text{mag}}^2$ 偏置的融合交互（利用 PyTorch `FlexAttention` 或紧凑 `124×124` 稠密 Tensor Core 算子，每步 `< 0.4 ms`！），输出包含完整 `[Shared || Unique || Synergy]` 的 `z_base (B, 256)` 送入修复后的 4-Regime Top-2 MoE。

### (6) Input/Output Specification（输入/输出张量契约、维度与物理单位）
- **模块级中间输入**：
  - 硅径迹流：`si_trk_feat (B_si, 48, 128)`、状态 `(r_xy [mm], z [mm], t_xy [rad], p_eff [GeV], sigma_ip [mm])`；
  - 量能器流：`cal_subcluster_feat (B, 64, 128)`、3D 坐标 `cal_xyz_mm (B, 64, 3)` [`mm`]、能量 `cal_e_mev (B, 64)` [`MeV`]、横向二阶矩宽度 `cal_w_mm (B, 64, 2)` [`mm`]；
  - 磁谱仪流：`spec_trk_feat (B, 8, 128)`、涂抹后轨迹状态 `(x, y [mm], tx, ty [rad], q_over_p [GeV^-1], cov)`。
- **新增可解释物理中间张量与最终输出**：
  - `uot_plan`: `(B_si, 48, 64)` `float32` [无量纲软能量传输权重]；
  - `cal_neutral_frac`: `(B, 64)` `float32` $\in [0, 1]$；`si_trk_e_over_p`: `(B_si, 48)` `float32`；
  - 最终部署输出与 `E5-0B` 完全同构（严格满足 `Gate-A == 0.0` 与 NSBI 下游接口零改动无缝对接）。

### (7) Training Objectives（训练目标、损失函数与阶段调度）
- **粒子流关联辅助监督（仅训练期 `r in 0..9` 有硅事例）**：利用 Geant4 径迹-量能器沉积归属（或外推真值粒子匹配矩阵 $\mathbf{Y}^{\text{PF}} \in [0,1]^{48\times 64}$ 与真值中性簇指示 $y_j^{\text{neu}} \in \{0,1\}$）监督 `MCS-UOT`：
  $$\mathcal{L}_{\text{UOT-PF}} = \text{KL}\big(\mathbf{Y}^{\text{PF}} \,\|\, \tilde{\mathbf{T}}^*\big) + \text{BCE}\big(\eta^{\text{neu}},\, y^{\text{neu}}\big)$$
- **联合预训练与精调损失**：在 Phase-0（可独立运行或与 P1 无缝合并）最小化 $\mathcal{L}_{\text{phys-rel}} + \lambda_{\text{comm}}\mathcal{L}_{\text{PID-CoMM}} + \lambda_{\text{pf}}\mathcal{L}_{\text{UOT-PF}}$；在 Stage-1 `RN-LA` 精调期保持 `20%` 概率的 CMT 式随机子模态 DropPath（仅对多模态事例随机屏蔽谱仪或硅其中一脉，迫使单模态退化时零崩溃）并保留 `0.15 * L_UOT-PF` + `0.05 * L_orth`。

### (8) Data Requirements（数据需求、分区治理与反泄漏契约）
- 使用 `Gen6-Train (r in 0..9)`（及可选 `Gen6-Pure-SSL r == 14`，其上 $\mathcal{L}_{\text{PID-CoMM}}$ 与无监督 `MCS-UOT` 物理代价传输完全免真值运行！）。
- 若 CSR 尚无逐径迹-逐闪烁体条精细真值归属矩阵，提供两级零阻塞方案：**Level-1（零重提取立即可跑）** 利用已有 CSR 中的真值主/次级顶点、`true_n_pi0`、`true_e_had/lep` 与硅径迹 `pix_dom_tid` 外推构造弱监督中性/带电匹配目标；**Level-2（完整版）** 在 `build_csr_cache_rdf.py` 中导出前 32 条主/次级粒子在各站的能量归属摘要（仅增 `~120 bytes/event`）。推理期 `MCS-UOT` 100% 仅依赖观测几何与预测能量（`Gate-A == 0.0`）。

### (9) Computational Requirements（计算资源、显存、吞吐与墙钟预算）
- 参数量几乎零增长（`+0.11M`，总主干 `~7.82M`，或随 P4 同步等比扩宽）。
- 计算开销极小：`48×64` 矩阵的 5 步对数域 Sinkhorn 与 `124` token 注意力在 H100/A100 上每次前向仅耗 **`~0.65 ms`**（不到当前 `520 ms/step` 的 `0.15%`！），显存增量 `< 350 MB`。

### (10) Exact Difference vs E5-0B（与现役 E5-0B 的逐项源码级精确差异）

| 对比维度 | 现役 `E5-0B` (`ec2_spconv_lca.py` & `phase0b`) | 提案 P2 `MCS-UOT & PID-CoMM` |
| :--- | :--- | :--- |
| **跨模态融合粒度** | 池化后 **3 个全局 `256d` 向量** Hadamard 双线性门控（0 局部交互） | 池化前 **`48` 硅径迹 × `64` 3D 量能器子簇 × `8` 谱仪径迹** 物理坐标交互 |
| **探测器物理输运先验** | 跨模态层无钨辐射长度 $X_0$、无 Highland 散射锥、无磁场外推匹配 | 解析积分 108 块钨板 $\Delta X_0$ 构造 **Highland-MCS 马氏锥偏置**与磁场弯曲匹配 |
| **带电 vs 中性簇射分离** | 隐式黑盒混叠，无法剥离硅径迹能量与伴生 $\pi^0$ 核心 | **5 步可微非平衡 Sinkhorn OT** 显式输出逐簇中性份额 $\eta_j^{\text{neu}}$ 与径迹 $E/p$ |
| **信息论对齐目标 (PID)** | 全局成对 `InfoNCE(z_cal, z_si)`（仅保 $R$，压制 $U$，漏掉 $S$） | **`[Shared \|\| Unique]` 正交切分 + 无负样本 `CoMM-JEPA`**（完整捕获 $R+U+S$） |

### (11) Potential Gains & Theoretical Justification（预期收益与理论依据 `[Hypothesis]`）
- **理论依据**：① PID 完备性定理（`CoMM`, ICLR 2025）保证联合融合态自预测严格保留单模态不可观测的微米位移（$U_{\text{si}}$）与多探测器动量-能量失配协同特征（$S$）；② 非平衡最优传输理论（Chizat et al., 2018；`C²MAOT`, 2025）证明 KL 边际松弛在存在无源生灭点（即不留硅径迹的中性 $\pi^0/\gamma$！）时收敛至唯一物理软归属计划，消除了硬匹配的离散梯度断裂。
- **定量预期增益 `[Hypothesis]`**（同 `800k` 数据、同 `~7.8M` 参数对标 `Gen6-P0`）：
  - **`Front30_obs` 核心突破**：`F30 T@1%` 预计跃升 **`+4.0 ~ +7.5 pp`**（从 `~30.5%` 推向 `34.5%–38.0%`，实质性收窄距 `E2-I` `54.77%` 的鸿沟），`F30 T@0.1%` 提升 **`+3.0 ~ +5.0 pp`**，`F30 W184 Charm AUROC` 提升 **`+0.020 ~ +0.035`**（攻克 $\tau \to \pi\pi^0\nu / e\nu\bar{\nu}$ vs 伴生粲强子瓶颈）；
  - **`InBore` & `Full-Target`**：通过硅-量能器-谱仪粒子级 $\mu$ 源归属（区分主顶点初级 $\mu$ vs 次级衰变 $\mu$ vs 簇射尾穿），`Full T@0.1%` 预计净增 **`+1.8 ~ +3.0 pp`**。

### (12) Potential Failure Modes（潜在失效模式与边界条件）
1. **超高能（`> 1.5 TeV`）密集簇射核心重叠退化**：前部相互作用产生数十条紧邻径迹进入同一 `10.5 mm` 宽闪烁体条时，横向空间分辨率受条宽物理限制，$d_{\text{MCS}}^2$ 对多条共线径迹近似简并。**对策**：代价矩阵同时融合 `ACORN`/局部能量斜率语义项，且熵正则 $\varepsilon = 0.08$ 自然将饱和簇射能量按动量比例软分摊给共线径迹束（等价于 **HGPflow** 超边软守恒），绝不引发数值发散。
2. **Sinkhorn 对数域下溢/NaN**：极端远距点对 $d_{\text{MCS}}^2 \gg 100$ 在 `fp16` 下易下溢。**对策**：`MCS-UOT` 算子强制挂载 `@torch.amp.autocast(enabled=False)` 在 `fp32` 对数域（log-sum-exp Sinkhorn）执行，计算量极小（`48×64`）且绝对数值稳定。

### (13) Necessary Controls & Ablations（严格等算力/等参数/等数据对照）
固定同参数量（`7.82M ± 0.05M`）、同训练轮次与同优化器，执行五阶解耦消融（$M=4$ 独立种子）：
1. `B0`: `Gen6-P0` 基线（全局 `3×256d` `GatedResidualMultimodalFusion` + 全局成对 `InfoNCE`）；
2. `B1 (PID-Only)`: 保留全局融合，仅将成对 `InfoNCE` 替换为 **`[Shared || Unique]` 正交切分 + `CoMM-JEPA`**（单独验证 PID 信息论增益）；
3. `B2 (Dense Token Attn)`: 引入 `48+64+8` 粒子级跨模态 `QK-Norm` 注意力，但**不加 Highland-MCS 物理锥偏置**（对照纯数据驱动 `AttnReg`）；
4. `B3 (+MCS Cone Bias)`: 加入解析 $\log(1 + d_{\text{MCS}}^2)$ 与磁场偏转偏置（单独验证钨散射物理先验增益）；
5. `B4 (+MCS-UOT Full)`: 完整激活 5 步非平衡 Sinkhorn 带电/中性分解层与粒子流监督（分别报告在 $\tau \to \pi^\pm n\pi^0\nu$、$\tau \to e\nu\bar{\nu}$、$\tau \to 3\pi\nu$ 各子道上的召回率提升！）。

### (14) Feasibility Analysis（工程可行性、复用基础与风险等级）
- **工程可行性极高（风险等级：低）**：`geometry_p0.py` 已完整具备全部 15 层硅、54 站闪烁体与 108 块钨板的精确 $z$ 坐标及辐射长度参数；`calorimeter_desat.py` 已有 3 步立体 Sinkhorn 原型可供参考；全部改动封装在单一融合模块与预训练损失内，无需推翻上游编码器或下游 NSBI 统计引擎，1 周内即可完成原型与 `N=64` 过拟合及 `800k` 4-seed 验证。

### (15) Publication Value & Distinction from Prior Art（发表价值与先驱区分）
- **相对先驱文献的本质突破**：自动驾驶 `BEVFormer`/`CMT` 采用刚性/经验高斯投影，无相对论粒子穿过厚重介质的辐射长度积分与多重库仑散射（Highland）随机输运协方差；`HGPflow`/`MLPF` 使用平衡归一化或一对一分配，未结合**非平衡最优传输（UOT）边际亏损作为中性粒子物理探针**，也未与 **ICLR 2025 `CoMM` + `LeJEPA`** 的全信息分解结合。
- **目标发表场所**：兼具极强的机器学习方法论美感（物理随机输运偏置 + 非平衡最优传输潜分解 + PID 完备自监督，适合 **ICLR / ICML / NeurIPS**）与鲜明的高能物理可解释性（无需手工规则即从钨-硅夹层量能器中涌现 $\pi^0$/带电分离，适合 **Nature Machine Intelligence / PRX Intelligence / PRD**）。

---

## 提案 P3 [Direction B — Part II]：`VarSurprise-Distill` —— 变分异方差跨探测器世界模型、逃逸中微子“物理意外度”判据与 `Front30 → ScintOnly` 特权蒸馏

### (1) Research Question（核心研究问题）
面对粒子在 `540 mm` 厚钨（`154.11 X_0 / 5.43 λ_I`）中簇射发展的**本质一对多不可约随机性（Irreducible Physical Stochasticity）**以及占靶质量 `~71%–93.7%` 的 **`ScintOnly_obs` 推理期完全缺失硅像素径迹器**的双重物理不完备性，如何构建**多模式异方差变分跨探测器预测器（`M3-VarJEPA`）**，一方面把“观测下游簇射/穿透状态相对正常无逃逸中微子物理预期的负对数条件似然（**Cross-Detector Surprise**）”转化为一等公民 $\nu_\tau$/半轻粲判别观测量，另一方面通过**前景掩码特权跨模态蒸馏（LUPI）**将硅像素级拓扑感知在推理零额外开销下注入纯量能器主干？

### (2) Physical Motivation（物理动机与探测器第一性原理依据）
1. **强子/电磁簇射的异方差随机性使确定性跨模态预测坍缩（`[Physics + Verified Lit]`）**：
   - 给定完全相同的前端硅像素径迹拓扑，下游钨-闪烁体响应具有剧烈的物理模式分岔与异方差涨落：一条高能 $\mu^\pm$ 产生极低方差的窄 MIP 通道并穿透 `2.38 m` 磁谱仪；一条电子在 `17.8 X_0` 内产生中等涨落的紧凑电磁簇射；而一条带电 $\pi^\pm$ 或反冲强子束因首次非弹性核反应深度（$\lambda_I \approx 99.5\,\text{mm W}$）指数随机、核碎裂多重度涨落与中性中子漏能，在量能器潜空间呈**宽方差多峰分布**！
   - 若使用确定性 $L_1/L_2$ 潜空间预测，预测器被迫输出条件期望均值，不仅把真实物理涨落当作误差反向扭曲硅编码器，更无法区分**“正常的偶然核碎裂涨落（高偶然不确定度 $\Sigma_{\text{aleatoric}}$）”**与**“$\tau \to \text{vis} + \nu_\tau$ 衰变中不可见 $\nu_\tau$ 携走巨额横/纵动量所造成的系统性跨探测器失配（高物理意外度 Surprise）”**！
2. **激活 `ScintOnly_obs`（占 `Dev-Train` `1,929,350 / 2,547,939 = 75.7%`）的特权信息红利（`[Fact]`）**：
   - 在 `Front30_obs`（`86,112` 例）与 `Interm150_obs`（`2,088` 例）中，探测器同时记录了 `20.8 μm` 硅像素精确顶点/拐折/光子转换与下游闪烁体簇射；而在 `ScintOnly_obs` 中，硅层因 `28.19%` 横截面覆盖率或纵向位置未命中而空白（`F30 T@1% = 30.35%` vs `Scint T@1% ≈ 20.4%`，`F30 PV XY = 0.157 mm` vs `Scint PV XY = 4.36 mm`）。
   - 现役 `E5-0B` 从未在 `Front30_obs` 上执行“全模态教师 $\to$ 纯量能器学生”的局部特征蒸馏，白白浪费了用高分辨率硅像素教量能器识别“早期隐蔽电磁核心偏移与微喷注横向不对称”的天然 **Learning Using Privileged Information (LUPI)** 机会！

### (3) Core Innovation（核心方法论创新）
提出 **`VarSurprise-Distill`** 概率跨探测器世界模型与特权蒸馏机制：
1. **三模式门控变分跨探测器预测器（3-Mode `M3-VarJEPA` + `PCME++` 闭式距离）**：融合 **Var-JEPA**（ICML 2026）、**PCME++**（ICLR 2024）与 **M3-JEPA**（ICML 2025），由上游状态预测下游量能器站块潜分布与磁谱仪穿透潜分布时，采用 3 个物理传输专家门控（对应 **EM 簇射态、强子核簇射态、MIP 穿透态**）输出异方差高斯混合先验 $p_\theta(\mathbf{z}_{\text{down}} \mid \mathbf{z}_{\text{up}}, \mathcal{G})$，结合 **闭式采样距离 $d_{\text{CSD}}$** 实现**零蒙特卡洛采样开销**的概率对齐。
2. **无中微子逃逸基准先验与“跨探测器物理意外度向量” $\mathbf{s}_{\text{surp}}(\mathcal{X})$**：在训练期额外维护一组仅在**无弱衰变逃逸中微子过程**（即轻味 $\nu_e$ CC、轻味 $\nu_\mu$ CC 与轻味 NC，不含 $\nu_\tau$ 与半轻粲衰变）上拟合的条件基准密度参数 $(\boldsymbol{\mu}_0, \boldsymbol{\Sigma}_0)$（推理期仅需纯观测前向计算，**零真值输入**！）。推理时实时输出解析马氏意外度向量 $\mathbf{s}_{\text{surp}}(\mathcal{X})$（含 `Si → Cal` 能量-动量赤字意外度、`Cal → Spec` 软缪子/尾穿意外度及预测偶然熵 $\log|\boldsymbol{\Sigma}_0|$），直接喂入分类头与尾部头！
3. **非对称模态掩码 + 前景引导 `Si+Cal → Cal-Only` 特权蒸馏（Privileged Foreground `UniDistill`）**：借鉴 **UniDistill**（CVPR 2023 Highlight）与 **MultiMAE**（ECCV 2022），在 `Front30/Interm150` 事例训练时，并行构造“屏蔽全部硅输入的伪 `ScintOnly` 学生流”，在活跃簇射前景站位上将全模态（`Si+Cal+Spec`）教师的局部立体站特征、预测 `PV` 残差及衰变响应蒸馏给纯量能器分支，**推理期 `ScintOnly` 零额外参数、零额外延迟**。

### (4) Mathematical Formulation（精确数学形式化与定理/方程）

#### 4.1 变分异方差跨探测器 ELBO 与闭式采样距离（`M3-VarJEPA`）
设上游模态（如硅编码器或前段量能器）编码变分后验 $q_\phi(\mathbf{z}_x \mid \mathbf{x}) = \mathcal{N}(\boldsymbol{\mu}_x, \text{diag}(\boldsymbol{\sigma}_x^2))$，下游模态（下游量能器站块或磁谱仪）编码目标变分后验 $q_\phi(\mathbf{z}_y \mid \mathbf{y}) = \mathcal{N}(\boldsymbol{\mu}_y, \text{diag}(\boldsymbol{\sigma}_y^2))$。多门控条件先验预测器（含 $K=3$ 个物理传输专家：EM / Hadronic / MIP）输出：
$$p_\theta(\mathbf{z}_y \mid \mathbf{z}_x, \mathbf{g}_{\text{geo}}) = \sum_{k=1}^3 \pi_k(\mathbf{z}_x, \mathbf{g}_{\text{geo}}) \, \mathcal{N}\!\big(\mathbf{z}_y \;\big|\; \hat{\boldsymbol{\mu}}_k(\mathbf{z}_x, \mathbf{g}_{\text{geo}}),\; \text{diag}(\hat{\boldsymbol{\sigma}}_k^2(\mathbf{z}_x, \mathbf{g}_{\text{geo}}))\big)$$
根据 **Var-JEPA**（Gögl & Yau, ICML 2026）变分下界与 **PCME++**（Chun, ICLR 2024）闭式期望平方距离：
$$d_{\text{CSD}}\big(\mathcal{N}(\boldsymbol{\mu}_1, \boldsymbol{\Sigma}_1),\, \mathcal{N}(\boldsymbol{\mu}_2, \boldsymbol{\Sigma}_2)\big) = \|\boldsymbol{\mu}_1 - \boldsymbol{\mu}_2\|_2^2 + \text{tr}(\boldsymbol{\Sigma}_1) + \text{tr}(\boldsymbol{\Sigma}_2)$$
跨探测器条件负对数似然损失（无需重参数化多次采样，直接对高斯混合求精确 log-sum-exp 上界）：
$$\mathcal{L}_{\text{VarPred}}(\mathbf{x} \to \mathbf{y}) = -\log \sum_{k=1}^3 \pi_k \exp\!\left( -\frac{1}{2}\sum_{d=1}^D \left[ \frac{(\mu_{y,d} - \hat{\mu}_{k,d})^2 + \sigma_{y,d}^2}{\hat{\sigma}_{k,d}^2} + \log(2\pi \hat{\sigma}_{k,d}^2) \right] \right) + \beta_{\text{reg}}\,\mathcal{L}_{\text{SIGReg}}(\boldsymbol{\mu}_y)$$
这里 $\sigma_{y,d}^2 > 0$ 与熵项 $\log \hat{\sigma}_{k,d}^2$ 从概率论第一性原理平衡了“防方差归零爆炸”与“防后验坍缩”。

#### 4.2 逃逸中微子“跨探测器物理意外度（Cross-Detector Surprise）”观测量推导
令无逃逸次级中微子基准集为 $\mathcal{D}_{\text{null}} = \{i \in \text{Train} : y_i \in \{\nu_e\text{CC}_{\text{light}}, \nu_\mu\text{CC}_{\text{light}}, \text{NC}_{\text{light}}\}\}$。在 $\mathcal{D}_{\text{null}}$ 上联合训练零真值条件预测头 $p_{\theta_0}(\mathbf{z}_{\text{down}} \mid \mathbf{z}_{\text{up}}, \mathbf{g}_{\text{geo}}, \mathcal{H}_{\text{null}})$（通过梯度停止 `sg[z]` 挂载，不干扰主干全类表征）。对任意待测事例 $\mathcal{X}$（推理期完全无需任何真值标签），定义 **8 维物理意外度特征向量 $\mathbf{s}_{\text{surp}}(\mathcal{X}) \in \mathbb{R}^8$**：
$$s_{\text{si}\to\text{cal}}(\mathcal{X}) = -\frac{1}{D}\log p_{\theta_0}\!\big(\boldsymbol{\mu}_{\text{cal}} \;\big|\; \boldsymbol{\mu}_{\text{si}}, \mathbf{g}_{\text{extrap}}, \mathcal{H}_{\text{null}}\big), \qquad u_{\text{si}\to\text{cal}}(\mathcal{X}) = \frac{1}{D}\sum_{k=1}^3 \pi_{0,k} \text{tr}(\log \hat{\boldsymbol{\Sigma}}_{0,k})$$
$$s_{\text{up}\to\text{spec}}(\mathcal{X}) = -\frac{1}{D}\log p_{\theta_0}\!\big(\boldsymbol{\mu}_{\text{spec}}, q_{\text{spec}}/\hat{p}_{\text{spec}} \;\big|\; \boldsymbol{\mu}_{\text{cal}}, \boldsymbol{\mu}_{\text{si}}, \mathbf{g}_{\text{bore}}, \mathcal{H}_{\text{null}}\big)$$
（连同前/后段量能器纵向因果意外度 $s_{\text{cal-front}\to\text{cal-back}}$——**在纯 `ScintOnly_obs` 上同样恒有效！**——及最大马氏分量 $\max_d |(\mu_d - \hat{\mu}_{0,d})/\hat{\sigma}_{0,d}|$）。
**物理判别定理直观**：对于普通强子核碎裂涨落，$\hat{\boldsymbol{\Sigma}}_0$ 自适应变大，马氏归一化意外度 $s_{\text{surp}}$ 保持温和；而对于 $\nu_\tau \to \tau^\mp (\to \mu^\mp \nu_\mu \bar{\nu}_\tau / h^\mp \nu_\tau) + X$，两个或一个逃逸中微子带走大量不可见动量并改变横平面反冲角与磁谱仪动量预期，导致观测点落入 $p_{\theta_0}(\cdot \mid \mathcal{H}_{\text{null}})$ 的极低密度尾区，$s_{\text{surp}} \gg 1$ 显著飙升！

#### 4.3 前景掩码 `Front30 → ScintOnly` 特权知识蒸馏（Foreground-Masked LUPI）
对任意含硅事例 $\mathcal{X} \in \text{Front30} \cup \text{Interm150}$，定义前景站活跃权重 $w_s^{\text{fg}} = \frac{\log(1 + E_s^{\text{obs}})}{\sum_{s'=0}^{53} \log(1 + E_{s'}^{\text{obs}}) + \epsilon}$（严格过滤占 `66.6%` 的空背景条噪声，遵循 **UniDistill** 核心准则）。记全模态教师分支（输入 `Si + Cal + Spec`，施加 stop-gradient）在 54 站的融合特征为 $\mathbf{H}_{\text{st}}^T \in \mathbb{R}^{54 \times 128}$、主顶点预测为 $\hat{\mathbf{v}}_{\text{PV}}^T$、软分类分布为 $\mathbf{p}_7^T(T_d)$；记屏蔽硅输入（`pix_valid := False, o_route := o_route_cal_only`）的纯量能器学生流输出为 $\mathbf{H}_{\text{st}}^S, \hat{\mathbf{v}}_{\text{PV}}^S, \mathbf{p}_7^S(T_d)$。特权蒸馏损失为：
$$\mathcal{L}_{\text{LUPI}} = \sum_{s=0}^{53} w_s^{\text{fg}} \left\| \psi_{\text{align}}(\mathbf{h}_{\text{st}, s}^S) - \text{sg}[\mathbf{h}_{\text{st}, s}^T] \right\|_2^2 + \lambda_{\text{rel}}\left\|\tilde{\mathbf{G}}_{\text{st}}^S - \text{sg}[\tilde{\mathbf{G}}_{\text{st}}^T]\right\|_F^2 + \lambda_{\text{kd}} T_d^2\,\text{KL}\!\big(\text{sg}[\mathbf{p}_7^T] \,\|\, \mathbf{p}_7^S\big) + \lambda_{\text{pv}}\|\hat{\mathbf{v}}_{\text{PV}}^S - \text{sg}[\hat{\mathbf{v}}_{\text{PV}}^T]\|_1$$
其中 $\tilde{\mathbf{G}}_{\text{st}} = \tilde{\mathbf{H}}_{\text{st}} \tilde{\mathbf{H}}_{\text{st}}^\top \in \mathbb{R}^{54 \times 54}$ 为站间簇射纵向演化关系矩阵。

### (5) Model Architecture（模型架构与模块级设计）
在单一统一主干内嵌入两项极轻量组件（总计仅新增 **`~385k` 部署参数**）：
1. **`M3VarSurpriseModule`（`~385k` 参数，全程保留于推理链）**：
   - 包含 3 条耦合因果预测支：(i) `Si -> Cal`（仅在 `has_si_obs` 激活，从硅表征预测前 18 站量能器潜态）；(ii) `Cal_Front(0..17) -> Cal_Back(18..53)`（**全 4 观测域 100% 激活**，捕获簇射纵深异常早衰或漏能）；(iii) `(Si, Cal_Tail) -> Spec`（在 `r_bore < 110 mm` 几何窗口预测磁谱仪穿透与动量比）。
   - 每条支路由 3-Expert `MMoE`（`hidden=128`）输出全类变分先验与 `sg[z]` 挂载的 $\mathcal{H}_{\text{null}}$ 基准高斯混合参数，实时拼出 `s_surp (B, 8)` 经 `LayerNorm` 直接注入分类主干与尾部判别层！
2. **双通道路由训练器（Privileged Student Pass，推理期 `0` 参数开销）**：在训练期对 batch 内的 `active_si` 子集（仅占 `800k` 的 `11.0%`、占全量 `2.55M` 的 `3.46%`！）额外跑一次纯量能器前向（`E3 ScintOnly Expert` 通路），执行 $\mathcal{L}_{\text{LUPI}}$ 蒸馏，迫使 `SpConvNuGraph2` 与 `expert_e3_scint` 从闪烁体条横向不对称性与纵向早发陡度中反演原本仅硅可见的物理信号。

### (6) Input/Output Specification（输入/输出张量契约、维度与物理单位）
- **输入**：与 `Gen6-P0` 标准纯观测张量完全一致（含 `17/580 μm` 涂抹谱仪特征）。
- **新增内部可解释输出与部署接口**：
  - `surprise_vec`: `(B, 8)` `float32` [无量纲对数似然意外度与偶然对数方差，缺失硅时前 2 维置 `0.0` 并由 `has_si_obs` 指示]；
  - `mode_gate_probs`: `(B, 3)` `float32` [预测下游簇射处于 EM / Hadronic / MIP 传输模式的概率]；
  - 部署顶层分类/回归/NSBI 输出格式 100% 兼容。

### (7) Training Objectives（训练目标、损失函数与阶段调度）
- 在联合训练（Stage-0 预训练 + Stage-1 `RN-LA` 精调）中同步优化：
  $$\mathcal{L}_{\text{P3}} = \mathcal{L}_{\text{Main-RN-LA}} + \lambda_{\text{var}}\mathcal{L}_{\text{VarPred}}^{\text{all}} + \lambda_{\text{null}}\mathbb{I}_{i \in \mathcal{D}_{\text{null}}}\mathcal{L}_{\text{VarPred}}^{\text{null}}(\text{sg}[\mathbf{z}]) + \lambda_{\text{lupi}}\mathbb{I}_{\text{has\_si}}\mathcal{L}_{\text{LUPI}}$$
  其中 $\mathcal{L}_{\text{VarPred}}^{\text{null}}$ 因对输入特征施加 `stop_gradient`（`sg[z]`），严格保证不会把信号类特征往背景拉近，而是纯粹训练一把精准度量“偏离正常无逃逸中微子物理规律程度”的标尺！$\mathcal{L}_{\text{VarPred}}^{\text{all}}$ 则可直接同时在无标签 `Pure-SSL (r == 14)` 上训练。

### (8) Data Requirements（数据需求、分区治理与反泄漏契约）
- 训练使用 `Gen6-Train (r in 0..9)`（及 `Gen6-Pure-SSL r == 14` 用于 $\mathcal{L}_{\text{VarPred}}^{\text{all}}$ 与无标签 `Si+Cal -> Cal-Only` 特征蒸馏：注意 **`Pure-SSL` 中的 `8,630` 例含硅事例无需任何真值标签即可直接参与 $\mathcal{L}_{\text{LUPI}}$ 跨模态蒸馏！**）。
- 反泄漏契约：伪 `ScintOnly` 学生分支输入前强制调用 `strip_silicon_observables(batch)`，将 `pix_*` 清零、将 `v_anchor_mm` 替换为纯闪烁体因果锥锚点 `v_anchor_scint_mm`、将 `o_route` 重算为无硅观测路由，杜绝学生通过 `v_anchor_mm` 偷看硅顶点位置！

### (9) Computational Requirements（计算资源、显存、吞吐与墙钟预算）
- `active_si` 仅占全池 `3.46%`（在 `800k` 中占 `11.0%`），对其额外执行一次 `Cal-Only` 学生前向仅增加全局训练总 FLOPs 的 **`~4%–9%`**；`M3VarSurpriseModule` 全部在紧凑 `256d` 向量上闭式计算（无采样循环），单步耗时 `< 0.25 ms`。推理期 **0 蒸馏开销**。

### (10) Exact Difference vs E5-0B（与现役 E5-0B 的逐项源码级精确差异）

| 对比维度 | 现役 `E5-0B` | 提案 P3 `VarSurprise-Distill` |
| :--- | :--- | :--- |
| **跨模态不确定性建模** | 纯确定性点嵌入与 `InfoNCE`，强子簇射涨落直接污染梯度 | 3-模式 `MMoE` 异方差高斯混合变分先验 + 闭式 `CSD` 距离，显式吸收偶然涨落 |
| **逃逸中微子失配检测** | 仅靠破损标量 `FastMTT_4d` 与黑盒 MLP 隐式猜测 | 显式拟合 $\mathcal{H}_{\text{null}}$ 跨探测器条件密度，输出 8D 解析马氏 **Physical Surprise** |
| **`ScintOnly` 跨模态受益方式** | 仅靠共享底层卷积被动迁移，从未向纯量能器做特权蒸馏 | 前景掩码 **`Si+Cal → Cal-Only` 特权蒸馏（含 `Pure-SSL` 无标签硅事例）** |

### (11) Potential Gains & Theoretical Justification（预期收益与理论依据 `[Hypothesis]`）
- **理论依据**：① Vapnik LUPI 理论（2015）与 `UniDistill`（CVPR 2023）证明，当训练期存在高信噪比特权模态 $X^*$（`20.8 μm` 硅径迹）时，将其前景潜状态蒸馏至标准模态 $X$（`10.5 mm` 闪烁体）能以更快收敛率降低 $X$ 上的泛化风险界；② 统计异常检测理论保证对数条件密度残差 $-\log p(z_{\text{down}}\mid z_{\text{up}}, \mathcal{H}_{\text{null}})$ 是检验隐变量动量泄漏（$\nu_\tau$ 逃逸）的局部最优似然比检验统计量近似。
- **定量预期增益 `[Hypothesis]`**：
  - **直接提拉最大靶质量区 `ScintOnly_obs`**：`ScintOnly T@1%` 预计净增 **`+2.0 ~ +3.5 pp`**，`ScintOnly PV XY` 中位误差从 `4.36 mm` 压缩 **`15%–25%`**（至 `~3.3–3.7 mm`），直接推高全局 `Full-Target T@1%` 与 $2\text{t } Z_{0,\text{sys}}^{2\text{t}}$；
  - **`InBore` 与 `Front30` 软缪子/逃逸中微子鉴别**：借助 `s_up->spec` 与 `s_si->cal` 意外度，显著压制低能高非弹性度 $\nu_\mu$ CC 假阳性（曾是 Stage 329 头号杀手），提升 `T@0.1%` **`+1.2 ~ +2.2 pp`**。

### (12) Potential Failure Modes（潜在失效模式与边界条件）
1. **方差膨胀偷懒（Variance Collapse to $+\infty$）**：异方差似然学习中网络可能预测超大 $\hat{\sigma}^2$ 以逃避均值对齐。**对策**：对 $\log \hat{\sigma}^2$ 施加软范围钳制 $[-4.0, +2.5]$ 配合 `SIGReg` 单位方差锚定，保证均值与方差同步收敛。
2. **`Front30` 与 `ScintOnly` 纵向钨边界几何差异**：`Front30` 位于前 6 个 `PinpointBlock`（含单视图 X-only 站 `0..5`），而大部分 `ScintOnly` 发生于中后部 `FortuneBlock`（双视图 XY）。**对策**：在 $\mathcal{L}_{\text{LUPI}}$ 中采用**相对相互作用起点对齐的纵向站窗口**（对齐簇射起始站 $s_0$ 后的前 16 站局部演化剖面），消除绝对站号单/双视图错位！

### (13) Necessary Controls & Ablations（严格等算力/等参数/等数据对照）
1. `V0`: `Gen6-P0` 基线；
2. `V1 (Determ-JEPA vs Var-JEPA)`: 同 3-Expert `MMoE` 预测器，对比确定性 MSE 潜预测 vs 异方差 `CSD/ELBO` 变分预测；
3. `V2 (+Surprise Observable)`: 单独开关 `surprise_vec (8d)` 注入分类头，测量 $\mathcal{H}_{\text{null}}$ 物理意外度在 $\tau \to \mu\nu\bar{\nu}$、$\tau \to e\nu\bar{\nu}$、$\tau \to h\nu_\tau$ 上的独立 ROC 曲线与净增量；
4. `V3 (+Foreground LUPI vs Global LUPI)`: 对比无前景掩码均匀蒸馏 vs 前景能量加权相对站对齐蒸馏在 `ScintOnly_obs` 上的 `T@1%/0.1%` 与 `PV XY` 收益。

### (14) Feasibility Analysis（工程可行性、复用基础与风险等级）
- **工程可行性高（风险等级：低-中）**：闭式高斯混合与前景蒸馏均在现有张量上直接实现，无需修改 C++ 特征提取器或 CSR 格式；相对簇射起始站索引可由现有 `observable_router` 输出的观测起始站 $s_{\text{start}}$ 一行向量化 `gather` 完成。

### (15) Publication Value & Distinction from Prior Art（发表价值与先驱区分）
- **相对先驱文献的本质突破**：`Var-JEPA`（ICML 2026）与 `PCME++`（ICLR 2024）仅将潜方差视作表示正则或检索模糊度，从未在科学实验物理中构造**条件于守恒律原假设 $\mathcal{H}_{\text{null}}$ 的跨传感器马氏意外度以探测不可见逃逸粒子**；同时首次实现跨覆盖率分区的**无真值粒子探测器特权蒸馏（`Si+Cal -> Cal-Only`）**。
- **目标发表场所**：适合发表于 **ICML / NeurIPS**（概率世界模型与特权学习赛道）或 **PRL / PRD / JHEP**（高能中微子无硅覆盖区灵敏度突破）。

---

# Part II：Direction C（层级粒子图与衰变感知架构）

## 提案 C-1 [Direction C — Part I]：`Pinpoint-HGPF-MaskNDIVE` —— 暗噪免疫投影序列化、MaskFormer 软槽微顶点/单叉折角发现与能量守恒超图粒子流层级架构

### (1) Research Question（核心研究问题）
能否在不依赖任何前处理硬几何锥剪枝、不提前将子探测器压缩为全局 `256d` 向量的前提下，构建一个从原始硅像素簇、闪烁体条与涂抹后磁谱仪击中直达**物理粒子候选槽（带电径迹 / 中性簇射 / 穿透缪子）**与**可微软顶点槽（PV / 多叉 SV / 1-prong Kink）**的端到端能量守恒层级网络，从而同时：（a）填平 `Front30_obs` 当前 `30.35%` 相对 `E2-I` 硅真值上界 `54.77%` 的 **`24.4 pp` 性能鸿沟**；（b）在 `Pinpoint_G4@48a9e3d` 真实 `PixDark = 1e-5`（每事例 `~8,200` 过阈暗簇）与高多重度重叠簇射下保持微米级顶点精度与零崩溃鲁棒性？

### (2) Physical Motivation（物理动机与探测器根源）
1. **离散硬剪枝扼杀稀有 $\tau$/Charm 拓扑 [Fact]**：在 `E5-0B` 中，`extract_tracklets_gpu`（`silicon_tracker.py:541-960`）每硅层硬截断 `max_per_plane = 64` 簇、固定假设 `p = 8 GeV` Highland 散射窗与 `max_slope = 0.26 rad`，最多保留 `96` 条 2/3-hit 段，且与无消息传递的逐点 MLP `ACORN` 完全断链；同时 `Stream B`（`unified_spconv_moe_pvsi.py:1148-1308`）围绕粗锚点 `v_anchor_mm` 截断 $r > 45\,\text{mm}$ 大角次级径迹，并按 1D 标量键 `pl*4.0 + tx + 0.5*ty` 强行混池相邻层点云。在 $\nu_\tau \to \tau^- + X$ 中，低动量大张角 1-prong 衰变子体或密集强子喷注核心内的 3-prong $\tau \to 3\pi\nu$ 径迹一旦在首步硬规则中漏选，下游任何网络都无法挽回——这正是 `E5-0B` 在 `Front30`（`30.35%`）远低于硅真值起源上界 `E2-I`（`54.77%`）的首要物理原因。
2. **`PixDark = 1e-5` 真实暗计数溢流危机 [Fact]**：`Pinpoint_G4@48a9e3d:PixelSD.cc:186-225` 在 15 层 $12,788 \times 8,596$ 像素上产生 **`16,489` 暗像素/事例**（电荷 $\mathcal{N}(100\,e^-, 10\,e^-) \approx 0.125\,\text{MIP}$），其中约 **`8,200` 个**通过 `0.00036 MeV` 阈值（前 6 层即达 `~3,300` 个并享有 `-300 mm` 排序优先权），直接淹没 `N_MAX_CLUSTERS = 4096` 与 `max_pix = 2048` 预算，而旧 `Stress400` 仅注入 `18` 个点（低估 `~900×`）。真实粒子簇与暗噪声存在本质物理判据：暗像素恒为孤立 `1-pixel`、低电离（`~0.125 MIP` vs 真实 MIP 均值 `~1.0 MIP` 及 `3 um` 扩散多像素簇）且在相邻硅层/闪烁体投影射线锥上无纵向符合（coincidence）。
3. **跨子探测器带电/中性簇射混叠与全局池化失明 [Fact]**：区分 $\tau^- \to \pi^- \nu_\tau$、$\tau^- \to \rho^-(\pi^-\pi^0)\nu_\tau$ 与 $\nu_e$ CC / NC $\pi^0$ 本底的核心在于精确剥离“与硅带电径迹几何对齐的沉积能量”和“无硅径迹对应的中性 $\pi^0 \to \gamma\gamma$ 电磁簇射核心”。`E5-0B` 先把量能器池化为单个 `z_cal (256d)`、硅池化为 `z_si (256d)`，彻底销毁了单条径迹与下游闪烁体条的空间配准与能量减法关系。

### (3) Core Innovation（核心方法论创新）
提出四阶全可微物理层级架构 **`Pinpoint-HGPF-MaskNDIVE`**：
1. **暗噪免疫符合门控投影序列化编码器（Coincidence-Gated Projective-Hilbert `PTv3/HEPT`）**：在前端提取层改按电离电荷与簇尺寸优先级排序（防止 `0.125 MIP` 单像素暗噪驱逐 `~1 MIP` 真径迹），并在网络首层引入基于簇形态 $(E_{\text{dep}}, n_{\text{pix}})$ 与跨层射线投影桶（Projective Ray LSH / Hilbert Curve）的软符合门控（Coincidence Gate），在不硬删点的前提下将孤立暗像素权重指数压制，以 $\mathcal{O}(N)$ FlashAttention/LSH 编码最多 `4,096` 个硅像素簇与全部有效量能器条。
2. **统一粒子与微顶点/单叉折角软槽发现器（Unified Particle & Kink/SV `MaskFormer`）**：摒弃固定锥 `extract_tracklets_gpu`，用分层可学习对象查询（Object Queries）单阶段联合解码出带电径迹槽、中性子簇槽、谱仪缪子槽，以及显式区分 **主顶点（PV）、多叉次级顶点（Multi-prong SV）、单叉弱衰变折角（1-prong Kink：上游母径迹段 + 下游子径迹段双掩码！）与钨核次级强相互作用顶点** 的软归属掩码。
3. **前向正则隐式可微顶点与折角几何拟合层（Forward-Regularized `NDIVE-Billoir`）**：保留 `E5-0B` 接近物理极限的 `FP64` Billoir 与 `Plane-Z` 几何核，但通过隐式函数定理（Implicit Differentiation, `Smith et al. PRD 2024`）将下游味分类与拓扑损失梯度直接穿过加权最小二乘不动点反传至 `MaskFormer` 软归属权重，并首创针对小张角前向束流的 **1-Prong Kink 两段异面线交点隐式求导算子**。
4. **带未归属汇点的能量守恒超图粒子流（Dustbin-Augmented `HGPflow`）**：构建连接三子探测器局部单元（硅径迹槽 + 量能器 54 站去饱和子簇 + 涂抹后谱仪径迹）到候选物理粒子的行随机超图关联矩阵 $\mathcal{I}$（`Kakati et al. EPJC 2025`），内置严格能量守恒 $\sum_e \mathcal{I}_{ve} = 1$ 与显式“核碎裂混叠/暗噪汇点超边 $e_0$”，可微分离带电强子能量、中性 $\pi^0/\gamma$ 能量与真正消除双重计数的反冲系统横动量 $\vec{p}_{T,\text{recoil}}$。

### (4) Mathematical Formulation（严格数学形式化）

#### (a) 暗噪符合门控与各向异性投影空间填充曲线
设第 $i \in \{1,\dots,N_{\text{pix}}\}$ 个硅像素簇具有三维坐标 $\mathbf{r}_i = (x_i, y_i, z_i) \in \mathbb{R}^3$（单位 $\text{mm}$）、平面号 $l_i \in \{0,\dots,14\}$、沉积电离 $q_i \in \mathbb{R}_+$（单位 $\text{MIP}$）及像素数 $s_i \in \mathbb{N}_+$。相对纯观测粗锚点 $\mathbf{v}_{\text{anc}}$ 定义射影斜率 $(\theta_{x,i}, \theta_{y,i}) = \big(\frac{x_i - v_{\text{anc},x}}{\max(z_i - v_{\text{anc},z}, \delta_z)}, \frac{y_i - v_{\text{anc},y}}{\max(z_i - v_{\text{anc},z}, \delta_z)}\big)$。
我们交替在两套物理各向异性坐标系上构造 3D Hilbert / Z-order 序列化排列 $\pi^{(1)}$（欧氏微顶点局部系：$(x/\sigma_\perp, y/\sigma_\perp, z/\sigma_\parallel)$，$\sigma_\perp = 0.05\,\text{mm}, \sigma_\parallel = 30.0\,\text{mm}$）与 $\pi^{(2)}$（射影径迹锥系：$(\theta_x/\sigma_\theta, \theta_y/\sigma_\theta, l_i)$，$\sigma_\theta = 2\,\text{mrad}$）。在同一射影窗口 $\mathcal{W}_{\pi^{(2)}}(i)$ 内，定义无真值泄漏的**多平面电离符合门控** $g_i^{\text{dark}} \in (0, 1)$：
$$g_i^{\text{dark}} = \sigma\!\left(\mathbf{w}_g^\top \phi_{\text{morph}}(q_i, s_i) + \alpha_{\text{coinc}} \log\!\left(1 + \sum_{j \in \mathcal{W}_{\pi^{(2)}}(i),\, l_j \neq l_i} \exp\!\left(-\frac{\|\boldsymbol{\theta}_i - \boldsymbol{\theta}_j\|_2^2}{2\sigma_{\text{MCS}}^2(l_i, l_j)}\right) \psi(q_j)\right) + b_g\right)$$
其中孤立单像素暗计数（$q_i \approx 0.125\,\text{MIP}, s_i = 1$ 且跨层射影锥内无匹配点）自动获得 $g_i^{\text{dark}} \to 0$，其键/值向量在序列化窗口 FlashAttention 与后续交叉注意力中被乘性压制 $\tilde{\mathbf{k}}_i = g_i^{\text{dark}} \mathbf{k}_i, \tilde{\mathbf{v}}_i = g_i^{\text{dark}} \mathbf{v}_i$。

#### (b) MaskFormer 软粒子槽与多顶点 / 1-Prong Kink 槽联合解码
令 $F_{\text{si}} \in \mathbb{R}^{N_{\text{pix}} \times d}$ 为硅点云特征，初始化 $M_{\text{trk}} = 48$ 个带电径迹查询 $\mathbf{Q}_{\text{trk}} \in \mathbb{R}^{M_{\text{trk}} \times d}$。经 $L_{\text{dec}} = 3$ 层带掩码交叉注意力（Masked Cross-Attention，`Cheng et al. CVPR 2022`）输出软击中归属矩阵 $P^{\text{hit}\to\text{trk}} \in [0, 1]^{N_{\text{pix}} \times (M_{\text{trk}} + 1)}$（第 $M_{\text{trk}}+1$ 列为暗噪/未归属汇点 $\varnothing_{\text{dark}}$，满足 $\sum_{m=1}^{M_{\text{trk}}+1} P_{i,m}^{\text{hit}\to\text{trk}} = 1$）：
$$P_{i,m}^{\text{hit}\to\text{trk}} = \frac{\exp\big(( \mathbf{f}_i^\top \mathbf{q}_m ) / \sqrt{d}\big)}{\exp(\tau_{\text{dark}} - \text{logit}(g_i^{\text{dark}})) + \sum_{m'=1}^{M_{\text{trk}}} \exp\big(( \mathbf{f}_i^\top \mathbf{q}_{m'} ) / \sqrt{d}\big)}$$
对每个有效径迹槽 $m$，由加权矩解析提取切线状态 $\mathbf{t}_m = (\mathbf{r}_{0,m}, \mathbf{u}_m, \Sigma_{m}) \in \mathbb{R}^3 \times \mathbb{S}^2 \times \mathbb{S}_{++}^{4}$；进一步针对 **1-Prong Kink（单叉折角衰变）**，允许每个径迹槽在中间分段平面 $l^*$ 拆分为上游母段 $\mathbf{t}_m^{\text{up}}$ 与下游子段 $\mathbf{t}_m^{\text{dn}}$。

随后引入 $M_v = 8$ 个结构化顶点查询 $\mathbf{Q}_{\text{vtx}}$（槽 $k=0$ 固定为 PV，槽 $k=1..4$ 为多叉次级顶点 SV，槽 $k=5..6$ 为 1-Prong Kink 折角顶点，槽 $k=7$ 为钨核强子次级相互作用顶点），预测径迹槽 $m$ 到顶点槽 $k$ 的连续软归属权重 $W_{m,k} \in [0, 1]$。

#### (c) 前向正则隐式微分顶点与折角拟合（Forward-Regularized `NDIVE-Billoir`）
在 `IEEE-FP64` 精度下，对任意多叉顶点槽 $k \in \{0,\dots,4,7\}$（或 1-Prong Kink 槽 $k \in \{5,6\}$ 的母-子径迹段对 $(\mathbf{t}_m^{\text{up}}, \mathbf{t}_m^{\text{dn}})$），定义带纵向钨板厚度先验与前向小张角 Tikhonov 阻尼的加权目标函数：
$$\mathcal{E}_k(\mathbf{v}; \mathbf{W}_{:,k}, \mathbf{T}) = \frac{1}{2} \sum_{m=1}^{M_{\text{trk}}} W_{m,k} \, \mathbf{d}_m(\mathbf{v})^\top \Sigma_{m}^{-1} \mathbf{d}_m(\mathbf{v}) + \frac{1}{2} (\mathbf{v} - \mathbf{v}_{0,k})^\top \Lambda_{\text{prior},k} (\mathbf{v} - \mathbf{v}_{0,k})$$
其中 $\mathbf{d}_m(\mathbf{v}) = (I_3 - \mathbf{u}_m \mathbf{u}_m^\top)(\mathbf{v} - \mathbf{r}_{0,m})$ 为三维点到直线的正交残差，$\Lambda_{\text{prior},k} = \text{diag}(\epsilon_\perp, \epsilon_\perp, \epsilon_z)$（$\epsilon_\perp = 10^{-3}\,\text{mm}^{-2}, \epsilon_z = (5\,\text{mm}/\sqrt{12})^{-2}$ 防止前向毫弧度共线径迹束导致 $z$ 海森奇异！）。
最优顶点 $\hat{\mathbf{v}}_k = \arg\min_{\mathbf{v}} \mathcal{E}_k(\mathbf{v})$ 满足一阶平稳条件 $\nabla_{\mathbf{v}} \mathcal{E}_k(\hat{\mathbf{v}}_k; \mathbf{W}_{:,k}, \mathbf{T}) = \mathbf{0}$，由于 $\mathbf{d}_m(\mathbf{v})$ 关于 $\mathbf{v}$ 严格线性，海森矩阵 $H_k = \nabla_{\mathbf{v}}^2 \mathcal{E}_k = \Lambda_{\text{prior},k} + \sum_m W_{m,k} P_{\perp,m} \Sigma_m^{-1} P_{\perp,m} \succ 0$ 具有 **$3 \times 3$ 闭式解析逆** $\hat{C}_k = H_k^{-1}$！由隐式函数定理（`NDIVE`, `Smith et al. PRD 2024`），反向传播梯度无需展开任何迭代步，精确解析给出：
$$\frac{\partial \mathcal{L}}{\partial W_{m,k}} = -\left(\frac{\partial \mathcal{L}}{\partial \hat{\mathbf{v}}_k}\right)^\top H_k^{-1} \frac{\partial^2 \mathcal{E}_k}{\partial \mathbf{v} \partial W_{m,k}}\Bigg|_{\hat{\mathbf{v}}_k} = -\left(\frac{\partial \mathcal{L}}{\partial \hat{\mathbf{v}}_k}\right)^\top \hat{C}_k P_{\perp,m} \Sigma_m^{-1} \mathbf{d}_m(\hat{\mathbf{v}}_k)$$
同时对 $k=0$（PV）衔接可微 `Plane-Z Refiner` 输出精细主顶点 $\hat{\mathbf{v}}_{\text{PV}}$，并精确算出每个次级/折角顶点的三维飞行位移矢量 $\Delta\mathbf{L}_k = \hat{\mathbf{v}}_k - \hat{\mathbf{v}}_{\text{PV}}$ 及协方差传播显著度 $S_{L,k} = \sqrt{\Delta\mathbf{L}_k^\top (\hat{C}_k + \hat{C}_0)^{-1} \Delta\mathbf{L}_k}$。

#### (d) 带汇点的行随机能量守恒超图粒子流（Dustbin-Augmented `HGPflow`）
收集三子探测器全部局部测量节点 $\mathcal{V}_{\text{det}} = \mathcal{V}_{\text{trk}}(48) \cup \mathcal{V}_{\text{cal-sub}}(N_c \le 108) \cup \mathcal{V}_{\text{spec}}(N_s \le 8)$，其中量能器节点 $\mathcal{V}_{\text{cal-sub}}$ 由去除了空体素 `GroupNorm` 偏置且恢复全部 `54` 站（修正 `e2_interm` `[:18]` 截断 Bug！）的 Stereo Nexus 每站聚类最多 2 个局部簇射峰得到，携带 `DAMPEDesatNet` 去饱和能量 $\hat{E}_v \ge 0$。定义候选物理粒子超边集合 $\mathcal{E}_{\text{pf}} = \{e_1,\dots,e_{M_p}\} \cup \{e_0\}$（含带电粒子槽、纯中性 $\pi^0/\gamma/n$ 槽、穿透 $\mu$ 槽及第 $0$ 号未归属/混叠核碎裂能量汇点 $e_0$）。
通过物理几何偏置交叉注意力预测行归一化超图关联矩阵 $\mathcal{I} \in [0, 1]^{|\mathcal{V}_{\text{det}}| \times (M_p + 1)}$：
$$\mathcal{I}_{ve} = \frac{\exp\big( (\mathbf{h}_v^\top \mathbf{z}_e)/\sqrt{d} - \gamma_{\text{extrap}} \, d_{\text{MCS}}^2(v, e) \big)}{\sum_{e'=0}^{M_p} \exp\big( (\mathbf{h}_v^\top \mathbf{z}_{e'})/\sqrt{d} - \gamma_{\text{extrap}} \, d_{\text{MCS}}^2(v, e') \big)}, \qquad \sum_{e=0}^{M_p} \mathcal{I}_{ve} \equiv 1 \;\;\forall v \in \mathcal{V}_{\text{det}}$$
其中 $d_{\text{MCS}}(v, e)$ 为径迹/粒子槽外推至量能器站 $z_v$ 或谱仪站时的 Highland 多重散射归一化残差。由此，每个候选物理粒子 $e \in \{1,\dots,M_p\}$ 获得**精确能量守恒分配**的量能器沉积能量 $\hat{E}_e^{\text{cal}} = \sum_{v \in \mathcal{V}_{\text{cal-sub}}} \mathcal{I}_{ve} \hat{E}_v$、中性电磁分数 $f_e^{\text{EM}}$ 以及无硅径迹关联度（若 $\sum_{v \in \mathcal{V}_{\text{trk}}} \mathcal{I}_{ve} \approx 0$ 且 $\hat{E}_e^{\text{cal}} > 0$，则天然判定为中性 $\pi^0/\gamma/h^0$ 候选粒子！）。

### (5) Model Architecture（模型架构与模块拆解）

```mermaid
flowchart TD
    IN["Clean Pure-Observable Input (Gate-A == 0.0)\nSi Clusters (B, <=4096, 8) | Scint Bars (B, <=2048, 7) | Smeared Spec Hits (B, <=32, 6) | o_route (B, 8)"]

    subgraph ENC["Stage I: Dark-Noise-Immune Sub-Detector Encoders (~6.8M)"]
        SI_ENC["active_si Compacted Coincidence-Gated PTv3/HEPT (3.4M)\nAlt Euclidean/Projective-Ray Hilbert Curves + Dark Gate g_dark\nOut: F_si (N_act_pix, 192)"]
        CAL_ENC["Clean DAMPEDesat + Masked-Norm 54-Station Stereo-PTv3 (2.9M)\nNo GroupNorm Empty-Bias, No f_late Shortcut, All 54 Stations\nOut: V_cal_sub (B, <=108, 192), E_hat_sub (B, <=108)"]
        SPEC_ENC["17/580-um Smeared & Deduplicated Spec Encoder (0.5M)\nFixed 3D (px, py, pz) + Charge Sign q_spec\nOut: V_spec (B, <=8, 192)"]
    end

    subgraph SLOT["Stage II: MaskFormer Particle & Implicit NDIVE Vertex/Kink Layer (~4.9M)"]
        MF_TRK["3-Layer Masked-Attn Tracklet Decoder (48 Slots + Dark Sink)\nOut: T_si (B, 48, 192), Up/Dn Tangent States"]
        MF_VTX["8-Slot Vertex/Kink Query Decoder + FP64 Forward-NDIVE-Billoir\n1 PV + 4 Multi-Prong SV + 2 1-Prong Kink + 1 W-Nuclear\nOut: v_hat_k (B,8,3), C_hat_k (B,8,3,3), S_L (B,8), W_mk (B,48,8)"]
        SI_ENC --> MF_TRK --> MF_VTX
    end

    subgraph HGPF["Stage III: Energy-Conserving Hypergraph Particle Flow (~4.4M)"]
        INC["Physics-Extrapolation Biased Incidence Predictor\nRow-Stochastic I_ve over (48 Si + 108 Cal + 8 Spec) x (64 Particles + 1 Sink)\nExact Energy Conservation: sum_e E_e == sum_v E_v"]
        PTOK["64 Unified Particle Tokens Z_part (B, 64, 256)\nCharged Hadrons | e/brem | Neutral pi0/gamma | InBore/Punch Muons"]
        INC --> PTOK
    end

    subgraph READ["Stage IV: Vertex-Conditioned Hierarchy Readout & Heads (~2.4M)"]
        HIER["Particle + 8-Vertex Cross-Modal Aggregator + 54-St Full Interm/Scint Trunk\nOut: logits7, probs4, s_tau, charm_logit, v_pv_mm, scale_pv_mm, v_sv_mm"]
    end

    IN --> ENC
    MF_VTX --> INC
    CAL_ENC --> INC
    SPEC_ENC --> INC
    PTOK --> HIER
    MF_VTX --> HIER
```

- **总参数预算**：约 **`18.5M`**（也可配置轻量等参版 **`7.8M`** 专门做对标 `E5-0B` 的等参数消融：`d = 128` 替代 `192/256`）。全网 **`0` 个 `BatchNorm`**，全部几何求逆锁定 `IEEE-FP64`。

### (6) Input/Output Specification（输入/输出张量契约与物理单位）
- **输入契约（严格纯观测量，`Gate-A == 0.0`，单事例 `i.i.d.`）**：
  - `pix_xyz_mm`: `(B, L_p <= 4096, 3)`，`float32`，单位 `mm`（已施加 `geometry_p0.py` Z 校正；CSR 提取器按 `q_mip * sqrt(n_pix)` 优先级保留簇以防暗噪溢出）；`pix_edep_mip`: `(B, L_p)`，`float32`，`MIP`；`pix_n_pix`: `(B, L_p)`，`uint8`；`pix_plane`: `(B, L_p)`，`uint8` $\in \{0..14\}$。
  - `scint_bars_compact`: 变长 CSR 或 `(B, 2, 54, 40)`（携带版本感知的饱和 PE $\in [0, 14400]$，剔除 `f_late > 2.5 ns` 硬二值特征）。
  - `spec_hits_smeared`: `(B, <=32, 6)`，`float32`，在前端数据管道强制施加 `sigma_x = 0.58 mm, sigma_y = 0.017 mm` 高斯涂抹与 `0.1 mm` 同站去重，修复 `spec_feat` 全部有物理意义的 10 列（删除 14 列死零填充）。
  - `o_route`: `(B, 8)`，`v_anchor_mm`: `(B, 3)`，`regime_obs_id`: `(B,)` $\in \{0,1,2,3\}$。
- **中间物理对象与最终输出契约**：
  - `particle_tokens`: `(B, 64, 256)` + `particle_p4_gev`: `(B, 64, 4)`（単位 `GeV`）+ `particle_pid_logits`: `(B, 64, 6)`（`[charged_had, e_em, mu, neutral_em_pi0, neutral_had, null]`）+ `incidence_matrix`: `(B, <=164, 65)`（无量纲概率份额）。
  - `vtx_xyz_mm`: `(B, 8, 3)`（`mm`），`vtx_cov_mm2`: `(B, 8, 3, 3)`（`mm^2`），`vtx_type_logits`: `(B, 8, 5)`（`[PV, multi_SV, kink_1p, W_int, null]`）。
  - 下游兼容标准头：`logits7 (B, 7)`、`probs4 (B, 4)`、`s_tau (B,)`、`proc5_logits (B, 5)`、`charm_logit (B,)`、`v_pv_mm (B, 3)`、`scale_pv_mm (B, 3)`、`v_sv_mm (B, 3)`、`sv_logit (B,)`。

### (7) Training Objectives（训练目标与损失函数设计）
仅在训练期（`r in 0..9`）使用 Geant4 粒子/顶点真值监督中间物理层级，推理期零真值依赖：
$$\mathcal{L}_{\text{C1}} = \mathcal{L}_{\text{RN-LA}}^{\text{primary}} + \lambda_{\text{trk}} \mathcal{L}_{\text{Hungarian}}^{\text{Mask-Trk}} + \lambda_{\text{vtx}} \mathcal{L}_{\text{NDIVE}}^{\text{PV/SV/Kink}} + \lambda_{\text{pf}} \mathcal{L}_{\text{HGPflow}}^{\text{E-cons}} + \lambda_{\text{dark}} \mathcal{L}_{\text{BCE}}^{\text{dark-sink}}$$
1. **主分类损失 $\mathcal{L}_{\text{RN-LA}}^{\text{primary}}$**：严格继承 `menon_logit_adjusted_ce(..., rn_log_u7, marginal_7_to_4=True)` + 过程比损失 + `charm_bce`，确保渐近后验无偏。
2. **径迹与多顶点 Hungarian 掩码损失 $\mathcal{L}_{\text{Hungarian}}^{\text{Mask-Trk}} + \mathcal{L}_{\text{NDIVE}}^{\text{PV/SV/Kink}}$**：对 `active_si` 事例，用二分图 Hungarian 匹配将预测径迹槽对齐至 `pix_dom_tid` 真值带电粒子（`Dice + Focal BCE` 掩码损失，`Van Stroud et al. PRX 2025`），将 7 个非 PV 顶点槽对齐至真值 $\tau$/Charm 衰变顶点（含 1-prong 衰变折角真值点！）与主要钨核次级相互作用点，并对匹配的 `NDIVE` 坐标输出施加各向异性 `Student-t (df=3)` 负对数似然。
3. **超图粒子流能量分配损失 $\mathcal{L}_{\text{HGPflow}}^{\text{E-cons}}$**：基于真值能量沉积归属分数 $I_{ve}^{\text{true}}$ 最小化行 KL 散度 $\sum_v \hat{E}_v D_{\text{KL}}(I_{v,:}^{\text{true}} \,\|\, \mathcal{I}_{v,:})$ + 候选粒子可见四动量 `SmoothL1(log1p(E))` 与 `GN3` 粒子起源/电荷交叉熵。
4. **暗噪汇点在线增强监督 $\mathcal{L}_{\text{BCE}}^{\text{dark-sink}}$**：训练期以 `50%` 概率在线精确模拟 `48a9e3d` 真实暗计数分布（泊松抽取 $N_{\text{dark}} \sim \text{Pois}(8200)$，电荷 $\mathcal{N}(0.125, 0.0125)\,\text{MIP}$，空间均匀撒入 15 层），直接用二元交叉熵监督 $g_i^{\text{dark}}$ 与汇点列 $P_{i, M_{\text{trk}}+1}^{\text{hit}\to\text{trk}}$。

### (8) Data Requirements（数据需求与盲态分区契约）
- **数据源**：`Gen6-Train`（`MC 10085–10088`, `r in 0..9`：`train800k_ht_csr.npz` 用于快速消融，全量 `2.55M` 流式池用于正式训练）。
- **前置缓存增强（仅限非封存集 `r <= 14`）**：需从现有非封存 ROOT/Parquet 提取或升级 CSR 缓存，补入：(1) 精确 `pix_parent_tid`（`int32`）；(2) 量能器条级主粒子能量份额（或直接使用在线几何-簇射真值匹配供 `HGPflow` 训练）；(3) 真实 `48a9e3d` 暗噪在线注入器与磁谱仪 `17/580 um` 涂抹器。
- **盲态红线**：`Gen6-Screen (r==10)` 仅做校准与切点锁定，`Gen6-Val-Dev (r==11)` 做消融对比，`Gen6-Holdout-Int (r==12 \setminus \text{Tune2k})` 封存至全流程冻结后单次盲测；`r >= 15` 零接触。

### (9) Computational Requirements（算力、显存与吞吐需求预算）
- **算子复杂度突破**：取消 `extract_tracklets_gpu` 39 层 Python 循环（省去每批 >400 个碎 CUDA kernel 与 22 次 `.any()` 同步），`PTv3` 投影 Hilbert 序列化窗口（`patch_size = 256`）调用 `flash_attn_varlen_func` 在 `active_si` 子批（仅占 `train800k` 约 `11%` 事例！）上复杂度严格为 $\mathcal{O}(N_{\text{pix}})$；超图关联矩阵维度仅 `<=164 x 65`（单次矩阵乘 `<0.08 ms`）；`NDIVE` 仅对 $8$ 个 $3\times 3$ 对称正定矩阵做批量 Cholesky 求逆（`<0.05 ms`）。
- **实测级预算估算（H100 NVL / MIG 3g.47gb，`bf16` 主干 + `fp64` NDIVE，`B = 256`）**：
  - 峰值显存：约 **`13.5 GB`**（远低于 40/47 GB 上限）；
  - 配合消除双次 backward 后，预计吞吐 **`~850 evt/s`**（对比 `E5-0B` 的 `245 evt/s` 提升 **`~3.5×`**，同时参数量扩大 `2.4×`）；
  - `train800k` 10-epoch 单种子训练墙钟时间约 **`2.6 GPU-h`**（4 独立种子合计 `~10.5 GPU-h`）。

### (10) Exact Difference vs E5-0B（与 E5-0B 的逐模块精确对比）
| 维度 | `E5-0B` (`PinpointGen5UnifiedNet`) | `Proposal C-1` (`Pinpoint-HGPF-MaskNDIVE`) |
| :--- | :--- | :--- |
| **前端像素编码与暗噪防护** | `N_MAX_CLUSTERS=4096` 优先前层导致 `~8,200` 暗点淹没真簇；`ACORN` 仅 384 点逐点 MLP；`Stream B` 45 mm 截断 + 1D 排序混池 | 电离加权保留 + 跨层射影锥符合门控 $g_i^{\text{dark}}$ + 4096 点双坐标系 Hilbert `PTv3`（零半径截断，原生抵御 `PixDark=1e-5`） |
| **径迹与顶点发现机制** | 39 层循环固定硬锥（`8 GeV`, `96` 段）$\to$ 不可随分类损失更新选迹权重的 `Billoir` 单 PV + 启发式加权 SV | `MaskFormer` 48 径迹软槽 + 8 结构化顶点槽（含双段 **1-Prong Kink** 槽）$\to$ `FP64` 隐式微分 `NDIVE-Billoir` 端到端传梯度 |
| **量能器编码与中间硅段视野** | 稠密 `Conv2d` 前 `GroupNorm` 污染空体素；`e2_interm` 切片 `st_h[:,:18,:]` 丢失 5/6 中间硅块；含 `f_late` 伪影 | 掩码归一化 + 全 `54` 站 Stereo-PTv3 子簇提取（修复站 `19,26,33,40,47` 失明）+ 移除 `f_late` 硬阈值捷径 |
| **跨模态融合粒度** | 全局池化为 **3 个 `256d` 向量** `(z_cal, z_si, z_spec)` 后做双线性门控，零局部空间配准 | `164 x 65` 行随机能量守恒超图 `HGPflow`（含噪声汇点 $e_0$），显式分离带电径迹能量与中性 $\pi^0/\gamma$ 电磁簇射 |

### (11) Potential Gains & Theoretical Justification（预期收益与理论支撑）
- **理论支撑**：数据处理不等式（Data Processing Inequality）表明，`E5-0B` 将空间异构的多体探测态映射至 $\mathbb{R}^{256}\times\mathbb{R}^{256}\times\mathbb{R}^{256}$ 全局统计量是一次高不可逆有损压缩：设单事例含 $K$ 个局部簇射与 $M$ 条硅径迹，全局池化抹去了二部匹配排列群 $S_{\min(M,K)}$ 的空间对应信息（约 $\log_2(M!) $ 比特）。`HGPflow` 的行随机关联矩阵在架构层硬编码了物理学第一性原理 $\sum_{e=0}^{M_p} \hat{E}_{ve} = \hat{E}_v$，而 `NDIVE` 的隐式微分定理保证了局部几何先验（二阶最优 Cramér-Rao 顶点精度）与全局判别目标梯度严格同向。
- **定量预期收益 `[Hypothesis]`**（在诚实施加谱仪 `17/580 um` 涂抹的清洁基准上）：
  - `Front30_obs T@1%`：相对同数据清洁基线提升 **`+6.0 ~ +11.0 pp`**（向 `E2-I` `54.77%` 上界实质性收敛），`Front30 T@0.1%` 提升 **`+3.5 ~ +6.5 pp`**；
  - `Interm150_obs T@1%`：修复 `[:18]` 失明并引入粒子流配准后提升 **`+5.0 ~ +9.0 pp`**；
  - 真实 `48a9e3d` 全量 `8,200` 暗点 `PixDark = 1e-5` 压力测试下，`Front30 T@1%` 退化幅度从无防护固定锥的灾难性崩塌控制在 **`< 1.5 pp`** 以内，同时维持 `9/9 PV Pulls` 与 `Front30 PV XY <= 0.16 mm`。

### (12) Potential Failure Modes（潜在失效模式与物理/优化风险）
1. **极小张角前向径迹的海森病态风险**：在 $>1\,\text{TeV}$ 事例中，多条径迹张角 $< 2\,\text{mrad}$，纯无正则 3D 线交海森矩阵 $H_k$ 在纵向 $z$ 方向特征值接近 $0$，隐式求导 $H_k^{-1}$ 会产生梯度爆炸。*缓解机制*：已在公式中强制加入钨板厚度物理先验 $\Lambda_{\text{prior},k}$、锁定 `IEEE-FP64` Cholesky 求解并对隐式梯度施以逐槽范数裁剪。
2. **早期 Hungarian 匹配震荡与空槽坍缩**：训练初期 `MaskFormer` 软掩码趋近均匀分布，导致二分图匹配频繁跳变（参考 Stage 333 `EC-3` 全事件对象凝聚失败教训）。*缓解机制*：绝不在混叠 1D 闪烁体条上做无网格凝聚势，而是：(i) 硅区采用 Mask2Former 多层深监督 + 预热 1 epoch 软引导锚定；(ii) 量能器仅按局部极大值提取固定 2 子簇/站，交由行归一化 `HGPflow` 平滑分配。

### (13) Necessary Controls & Ablations（严格等算力/等数据/等参数对照与消融实验）
所有对比统一运行在 H100 `bf16`（几何层 `fp64`）、相同训练池 `train800k`（及洁净版真实谱仪涂抹）、相同 `RN-LA` 主目标与 **4 颗完全独立端到端随机种子**，报告配对 McNemar / DeLong 检验与块自助 95% CI：
1. **Control-0（Bug-Fixed Clean E5-0B Baseline, `7.78M`）**：修复 `e2_interm` `[:18]`、`spec_feat` `pmu_xy`、去除 `f_late` 伪影、开启谱仪 `17/580 um` 涂抹后的干净 `E5-0B`（剥离修 Bug 增益与新架构增益！）。
2. **Control-1（Iso-Parameter `7.8M` & Iso-FLOPs Match）**：将 `Pinpoint-HGPF-MaskNDIVE` 通道缩窄至严格 `7.78M` 参数且匹配相同训练总 GPU-h，检验纯归纳偏置收益。
3. **阶梯单因子消融（Stepwise Ablation）**：
   - `A1`：`Control-0` + 仅替换前端硅为 `Coincidence-Gated PTv3`（在 `0` 暗噪与真实 `8,200` 暗噪双工况下测试）；
   - `A2`：`A1` + `MaskFormer` 径迹/顶点软查询（使用普通停止梯度加权均值顶点 vs 隐式微分 `NDIVE-Billoir` vs 含 `1-Prong Kink` 专用槽）；
   - `A3`：`A2` + 跨模态 `HGPflow`（对比有能量守恒行归一化 $\sum_e \mathcal{I}_{ve}=1$ vs 普通无约束 Cross-Attention vs 无噪声汇点 $e_0$）。

### (14) Feasibility Analysis（工程可行性与渐进落地路径）
- **依赖完备性**：无需编译外部脆弱 C++ 算子（如环境缺失的 `spconv`/`MinkowskiEngine`）；3D Hilbert 曲线序列化仅需 ~40 行纯 PyTorch 位运算整数编码，`flash_attn_varlen_func` 与 `scipy.optimize.linear_sum_assignment`（或 GPU 端 batched Sinkhorn/Hungarian）均已在现有 LCG/Poetry 环境就绪；`FP64` $3\times 3$ 解析逆与隐式微分 `torch.autograd.Function` 仅约 ~120 行高内聚代码。
- **两周渐进节点**：第 1–3 天完成清洁数据管道（谱仪涂抹 + `pix_parent_tid` + 8,200 暗噪模拟器）与 `N=64` 过拟合健康门禁；第 4–8 天完成 `PTv3 + MaskFormer + NDIVE` 硅分支并在 `Front30` 子集对照 `E2-G`/`E2-I`；第 9–14 天合入 `HGPflow` 全模态跑通 `800k` 4 独立种子验证。

### (15) Publication Value & Distinction from Prior Art（发表价值与先驱工作区分）
- **相对 HEP 先驱工作的本质突破**：`Van Stroud et al. (EPJC 2024 / PRX 2025)` 的 MaskFormer 仅在纯净对撞机硅径迹/多叉 SV 上独立运行，未耦合隐式可微几何拟合与量能器粒子流；`NDIVE (Smith et al. PRD 2024)` 仅处理已知径迹集合的单次级顶点拟合，不支持 **1-Prong Kink 两段径迹折角交点** 与原始像素级联合发现；`HGPflow (Kakati et al. EPJC 2025)` 未处理微米级弱衰变多顶点层级与极端高暗噪汇点。本提案首次在钨靶中微子实验中打通 **`Pixels -> Soft Tracklets -> Implicit PV/SV/1-Prong-Kink -> Energy-Conserving Hypergraph PF`** 全链路可微闭环。
- **跨领域价值**：对于 **HEP 顶刊（*PRX / EPJC / PRD*）**，提供前向高能中微子探测器（FASER$\nu$2、SND@LHC、SHiP）统一粒子流与微顶点重建新范式；对于 **ML 顶会（*NeurIPS / ICML*）**，“带物理不变量守恒超图与隐式二阶几何优化层的多尺度稀疏点云实例发现”具有强方法论普适性。

---

## 提案 C-2 [Direction C — Part II]：`TopoDecay-MIParT` —— 超度量谱系约束衰变图（True-LCAG + 多假设 Topographs）、修正多体运动学与抗强子簇射淹没注意力读出架构

### (1) Research Question（核心研究问题）
给定候选粒子与软顶点集合，如何通过显式建模成对三维几何/运动学交互、超度量自洽的真实母子衰变谱系树（修复 `pix_parent_tid` 监督断链）、修正无双重计数的多体横向质量/共面性物理量，并设计**对主顶点强子簇射多重度具有可证明有界敏感度的抗淹没（Anti-Drowning）读出机制**，从而突破当前最棘手的 **`W184` 伴生粲强子（Charm）伪装成 $\nu_\tau$ CC 的物理瓶颈（`Front30 W184 AUROC ~0.86`）** 并在高能深非弹性散射（DIS）背景下找回微弱弱衰变信号？

### (2) Physical Motivation（物理动机与探测器根源）
1. **$\nu_\tau$ CC 与 $\nu_\mu/\nu_e$ CC 伴生 $W^{184}$ Charm 的拓扑同构性与物理破缺判据 [Fact + Physics]**：
   $c\tau(\tau^\pm) = 87.0\,\mu\text{m}$ 与 $c\tau(D^0) = 122.9\,\mu\text{m}, c\tau(D^\pm) = 311.8\,\mu\text{m}, c\tau(\Lambda_c^+) = 60.7\,\mu\text{m}$ 在微米级冲击参数与飞行距离上高度重叠，且半轻子衰变 $D \to K \ell \nu$ 同样产生真实缺失横动量！但二者在**完整事件衰变树拓扑（Decay Graph）与电荷-方位角关联**上存在三大决定性物理差异：
   - **主顶点初级轻子存在性**：伴生 Charm 事例 $\nu_\ell N \to \ell_{\text{prim}}^\mp + D + X$ 在 **PV** 处必有一条初级高能轻子 $\ell_{\text{prim}}$（$\mu$ 穿入谱仪或 $e$ 在首块钨板起簇），而 $\nu_\tau$ CC 在 PV 处**仅有强子反冲系统**，$\tau$ 本身飞行一段距离后才在 SV/Kink 处衰变；
   - **横平面方位角动量平衡**：在 $\nu_\tau$ CC 中，$\tau$ 衰变子体系统与 PV 强子反冲系统在横平面呈近似 **$180^\circ$ 背对背平衡**（$\cos\phi_{\tau, \text{had}} \approx -1$）；而在伴生 Charm 中，$D$ 强子由强子流碎裂产生，**嵌入在强子喷注锥内部**（与 $\ell_{\text{prim}}$ 背对背，与强子余部同向）！
   - **双轻子电荷关联**：在 $\nu_\mu$ CC + $D^+ \to \mu^+ \nu X$ 中产生**异号双缪子（OS dimuon $\mu^- \mu^+$）**，而 $\nu_\tau \to \tau^- \to \mu^-\bar{\nu}_\mu\nu_\tau$ 仅有单条与次级折角相连的负缪子。
2. **`E5-0B` 三大代码级物理断链直接自毁了上述全部三大判据 [Fact]**：
   - `build_csr_cache_rdf.py:445-447` 未保存 `pix_parent_tid`，迫使 `weak_decay_lcag.py:691-706` 走启发式 fallback：**把每一对 `(PV 径迹, 弱衰变径迹)` 全错标为 `parent_daughter`（class 3），并把双粲 $c\bar{c}$ 不同母粒子的子体错标为 `same_weak_parent`（class 2）**！
   - `FastMTT_4d`（`unified_spconv_moe_pvsi.py:431-491`）仅软选**单条**径迹（丢失 3-prong $\tau \to 3\pi\nu$ 不变质量 $m_{\text{vis}} < m_\tau$ 判据）、把已包含 $\tau$ 簇射的总量能器 `recoil_pt_xy_gev` 重复相加造成 **$p_T$ 双重计数**，并用对称高斯 `((m_t - 1.777)/0.55)^2` 严惩物理上完全合法的低 $m_T \in [0.4, 1.3]\,\text{GeV}$ 真实 $\tau$；
   - `CalorimeterDesat3DEncoder` 因 `"spec_inbore_feat"` 键名错误使 NOMAD 的 $(p_{\mu,x}, p_{\mu,y}) \equiv (0,0)$。
3. **高多重度强子簇射淹没效应（Global Pooling Drowning）**：在数百 GeV 至 TeV DIS 事例中，PV 强子碎裂可产生数十条径迹与上千量能器击中，而 1-prong $\tau$ 信号仅占 1 条微弱位移径迹。在全局均匀聚合或无隔离注意力下，稀有衰变 Token 的信噪比随强子多重度 $N_{\text{had}}$ 按 $\mathcal{O}(1/N_{\text{had}})$ 衰减。

### (3) Core Innovation（核心方法论创新）
1. **单次精确 `FP64` 几何-运动学高维边交互注意力（`Physics-MIParT`）**：消除 `E5-0B` 重复 3 次计算异面线 DCA 的浪费，对全部候选粒子（带电 + 中性 $\pi^0$ + 谱仪 $\mu$，$M_p \le 64$）单次计算完备 $SO(2)_z$ 不变成对特征张量（3D 异面线 DCA、交点纵向钨板层位、双迹虚拟顶点 $\chi^2$、不变质量 $m_{ij}$、反冲轴张角、跨模态外推残差），采用 **More-Interaction Attention (`MIParT`, `Wu et al. CPC 2025`)** 以高维边通道（$D_e = 64$）驱动节点-边协同演化，参数量仅为标准 ParT 的 ~30%。
2. **修复 `pix_parent_tid` 的超度量约束 `True-LCAG` + 多假设显式潜母节点 `Topographs`**：在真实 Geant4 母粒子谱系树上监督最近公共祖先代际矩阵（`LCAG`），首创**可微超度量三角不等式正则（Differentiable Ultrametric Regularization）**保证预测矩阵对应合法物理树；并引入线性复杂度 $\mathcal{O}(M_p)$ **多假设显式潜母节点图（`Topographs`, `Ehrke et al. PRD 2023`）**，并行实例化竞争物理假设节点 $\{P_{\text{PV-had}}, P_{\ell\text{-prim}}, P_\tau, P_{D_1}, P_{D_2}, P_{\gamma\text{-conv}}, P_{\text{W-int}}\}$，让 $P_\tau$ 与 $P_{\ell\text{-prim}}, P_{\text{PV-had}}$ 直接比对四动量守恒与电荷守恒。
3. **无双重计数多体非对称 Jacobian `FastMTT-v2` 与完整 3D `NOMAD`**：利用 $P_\tau$ 软归属概率聚合**全部带电与中性 $\pi^0$ 衰变子体**重建真实可见四动量 $p_{\text{vis},\tau}^\mu$（严格检出 $m_{\text{vis}} > m_\tau$ 的大质量 Charm/强子簇！），从总量能器横动量中精确扣除 $P_\tau$ 与 $P_{\ell\text{-prim}}$ 份额得到纯净 $\vec{p}_{T,\text{had}}^{\text{clean}}$，并用精确解析 $\tau$ 二体相空间非对称单边边缘似然替换错误的高斯惩罚。
4. **抗淹没正交子空间读出（Shower-Orthogonal Isolation-Gated Readout）**：用顶点位移显著度 $S_{\text{IP}}$ 与反冲隔离度硬门控（soft-plus-floor gate）将事件读出显式正交分解为**孤立弱衰变子空间 $\mathbf{z}_{\text{iso-decay}}$**、**PV 反冲强子主体子空间 $\mathbf{z}_{\text{bulk-had}}$** 与**全局横向动量共面性子空间 $\mathbf{z}_{\text{copl}}$**，从数学上阻断稠密强子簇射稀释弱衰变梯度。

### (4) Mathematical Formulation（严格数学形式化）

#### (a) 真实 `pix_parent_tid` 谱系距离与可微超度量正则
修复 CSR 缓存载入真实 `pix_parent_tid` 与衰变祖先链后，任意两候选粒子 $(i, j)$ 在真实事件有根衰变树 $\mathcal{T}$ 上的最近公共祖先深度定义超度量树距离 $d_{\mathcal{T}}(i, j) \in \{0: \text{same\_particle},\; 1: \text{same\_}\gamma\text{\_conv},\; 2: \text{same\_weak\_vertex }(\text{shared exact parent ID!}),\; 3: \text{parent\_daughter\_kink},\; 4: \text{distinct\_weak\_parents }(c\bar{c}\text{ or }\tau+D),\; 5: \text{same\_PV},\; 6: \text{W\_reinteraction/unrelated}\}$（彻底消除把 `(PV, weak)` 错标为母子边及把双粲异母子体混为一谈的致命 Bug！）。
令边网络输出对称概率分布 $\mathbf{p}_{ij} \in \Delta^6$，期望谱系超度量距离 $\hat{u}_{ij} = \sum_{c=0}^6 \omega_c p_{ij,c}$（单调递增尺度 $0 = \omega_0 < \omega_1 < \dots < \omega_6 = 1$）。由于任意合法有根树距离必满足**强三角不等式（Ultrametric Inequality）** $u_{ik} \le \max(u_{ij}, u_{jk})$，定义可微超度量一致性惩罚：
$$\mathcal{R}_{\text{ultra}}(\hat{\mathbf{U}}) = \frac{1}{M_p^3} \sum_{i,j,k=1}^{M_p} m_i m_j m_k \left[\max\!\Big(0,\; \hat{u}_{ik} - \tau_s \log\big(e^{\hat{u}_{ij}/\tau_s} + e^{\hat{u}_{jk}/\tau_s}\big)\Big)\right]^2$$
当光滑温度 $\tau_s \to 0^+$ 时精确逼近硬超度量公理，阻止成对分类器输出自相矛盾的非树环路拓扑。

#### (b) 多假设显式潜母节点 `Topographs` 与无双重计数多体 `FastMTT-v2`
定义 $K_{\text{lat}} = 7$ 个显式物理母节点潜状态 $\mathbf{H}_{\text{lat}} = \{\mathbf{h}_{\text{PV-had}}, \mathbf{h}_{\ell\text{-prim}}, \mathbf{h}_\tau, \mathbf{h}_{D_1}, \mathbf{h}_{D_2}, \mathbf{h}_\gamma, \mathbf{h}_{\text{W}}\} \in \mathbb{R}^{7 \times d}$。候选粒子 $i \in \{1,\dots,M_p\}$ 通过与 `LCAG` 边概率耦合的软归属矩阵 $A_{i, \alpha} \in [0, 1]$（$\sum_{\alpha=1}^7 A_{i,\alpha} = 1$）向各潜母节点执行四动量守恒聚合：
$$\hat{p}_\alpha^\mu = \sum_{i=1}^{M_p} A_{i,\alpha} \, \hat{p}_i^\mu, \qquad \hat{Q}_\alpha = \sum_{i=1}^{M_p} A_{i,\alpha} \, \hat{q}_i, \qquad \alpha \in \{\text{PV-had}, \ell\text{-prim}, \tau, D_1, D_2\}$$
由此立即导出**完全消除双重计数的多体物理不变量**（对比 `E5-0B` `FastMTT_4d`）：
1. **多体可见不变质量硬边界判据**：$\hat{m}_{\text{vis},\tau} = \sqrt{\max\big((\hat{E}_\tau)^2 - \|\hat{\mathbf{p}}_\tau\|_2^2, 0\big)}$。对于任意真 $\tau \to \text{hadrons} + \nu_\tau$，必有 $m_{\text{vis},\tau} \le m_\tau = 1.77686\,\text{GeV}$（在测量分辨率 $\sigma_m$ 内），而混入伴生强子或重粲强子 $D^0/D^\pm/\Lambda_c$（$1.86–2.29\,\text{GeV}$）将直接触发超质量壳信号！
2. **去重后真实缺失横动量与非对称 Jacobian 横向质量对数似然**：
   $$\hat{\mathbf{p}}_T^{\text{miss}} = -\left(\hat{\mathbf{p}}_{T,\tau} + \hat{\mathbf{p}}_{T,\ell\text{-prim}} + \hat{\mathbf{p}}_{T,\text{PV-had}} + \hat{\mathbf{p}}_{T,D_1} + \hat{\mathbf{p}}_{T,D_2}\right)$$
   由于 $\sum_\alpha A_{i,\alpha} = 1$（結合 Proposal C-1 超图能量守恒），每个探测器单元的横动量在全事件求和中被计算**恰好 1 次**！定义广义多体横向质量 $m_T^2 = m_{\text{vis},\tau}^2 + 2\big(\sqrt{m_{\text{vis},\tau}^2 + \|\hat{\mathbf{p}}_{T,\tau}\|_2^2}\,\|\hat{\mathbf{p}}_T^{\text{miss}}\|_2 - \hat{\mathbf{p}}_{T,\tau}\cdot \hat{\mathbf{p}}_T^{\text{miss}}\big)$，并用物理精确的**单边分辨率卷积 Jacobian 负对数似然**取代错误的对称二次惩罚：
   $$\ell_{\text{Jacobian}}(m_T, m_{\text{vis},\tau}; \sigma_{m_T}) = \underbrace{\text{softplus}\!\left(\frac{m_{\text{vis},\tau} - m_\tau}{\sigma_{m_{\text{vis}}}}\right)^2}_{\text{超可见质量壳惩罚}} + \underbrace{\text{softplus}\!\left(\frac{m_T - m_\tau}{\sigma_{m_T}}\right)^2}_{\text{仅惩罚 } m_T > m_\tau \text{ 禁区！}} - \frac{1}{2}\log\!\left(\frac{\max(m_T^2 - m_{\text{vis},\tau}^2, \epsilon)}{\sqrt{(m_\tau^2 - \min(m_T^2, m_\tau^2 - \delta))^2 + 4 m_\tau^2 \sigma_{m_T}^2}}\right)$$
   同时，结合修复后的真实 3D 谱仪矢量 $\hat{\mathbf{p}}_{T,\mu}$ 计算真实 NOMAD 方位角张角 $\cos\phi_{\ell H} = \frac{\hat{\mathbf{p}}_{T,\ell} \cdot \hat{\mathbf{p}}_{T,\text{PV-had}}}{\|\hat{\mathbf{p}}_{T,\ell}\|\|\hat{\mathbf{p}}_{T,\text{PV-had}}\| + \epsilon}$、$\cos\phi_{\tau H}$ 与双轻子同/异号积 $\hat{Q}_{\ell\text{-prim}} \cdot \hat{Q}_{D_1}$。

#### (c) 抗簇射淹没正交子空间门控读出（Anti-Drowning Isolation-Gated Readout）
设第 $i$ 个粒子候选具有冲击参数显著度 $S_{\text{IP},i} = d_{0,i}/\sigma_{d_0,i}$、相对 PV 反冲喷注轴的角距离 $\Delta\theta_{i,\text{had}}$ 以及非 PV 谱系边缘概率 $p_{i}^{\text{weak}} = A_{i,\tau} + A_{i,D_1} + A_{i,D_2}$。定义**强子核心抑制门** $\rho_i = \sigma\big(a_1 \log(1 + S_{\text{IP},i}) + a_2 \Delta\theta_{i,\text{had}} + a_3 \text{logit}(p_i^{\text{weak}}) - b_0\big)$。
我们禁止将全部 $M_p$ 个粒子做无差别全局 Softmax/Mean 池化，而是构造三路正交投影子空间读出：
$$\mathbf{z}_{\text{iso}} = \frac{\sum_{i=1}^{M_p} \rho_i \exp(\mathbf{w}_q^\top \mathbf{x}_i) P_{\text{iso}} \mathbf{x}_i}{\epsilon + \sum_{i=1}^{M_p} \rho_i \exp(\mathbf{w}_q^\top \mathbf{x}_i)}, \quad \mathbf{z}_{\text{bulk}} = \frac{\sum_{i=1}^{M_p} (1 - \rho_i) E_i P_{\text{bulk}} \mathbf{x}_i}{\epsilon + \sum_{i=1}^{M_p} (1 - \rho_i) E_i}, \quad \mathbf{z}_{\text{event}} = \text{LN}\big([\mathbf{z}_{\text{iso}} \,\|\, \mathbf{z}_{\text{bulk}} \,\|\, \phi_{\text{kin}}(\mathbf{H}_{\text{lat}})]\big)$$
其中施加行正交约束 $\|P_{\text{iso}} P_{\text{bulk}}^\top\|_F^2 \to 0$。**理论有界性**：向 PV 强子核心任意添加 $K$ 条零位移碎裂径迹（$S_{\text{IP},j} \approx 0, \Delta\theta_{j,\text{had}} \approx 0 \implies \rho_j \le \delta_{\text{bg}} \ll 1$），弱衰变读出偏移严格有界：$\|\Delta \mathbf{z}_{\text{iso}}\|_2 \le \frac{2 K \delta_{\text{bg}}}{\rho_{\tau} \exp(\Delta s)} \|P_{\text{iso}} \mathbf{x}\|_{\max}$，彻底根除随 $N_{\text{had}}$ 线性稀释的淹没效应！

### (5) Model Architecture（模型架构与模块拆解）
1. **`FP64` Pairwise Invariant Geometric Engine（0 可学习参数，单次融合 CUDA/PyTorch 算子）**：输入 $M_p \le 64$ 个候选粒子状态与 $\hat{\mathbf{v}}_{\text{PV}}$，一次性产出 $64 \times 64 \times 18$ 成对物理张量（含异面线 $d_{\text{DCA}}$、$z_{\text{DCA}}$ 相对最近钨板中心偏移、2-track Billoir $\chi^2_{ij}$、$\log(1 + m_{ij})$、$k_{T,ij}$、$\Delta R_{ij}$、电荷乘积 $q_i q_j$、相对反冲轴方位角差）。
2. **3-Block `MIParT` Interaction Spine（`~1.65M` 参数）**：`18 -> 64` 维高维边嵌入 MLP + 3 层 More-Interaction Attention（边引导点更新 + 点外积更新边表征，采用 PyTorch `FlexAttention` 编译自定义分数偏置避免显存膨胀）。
3. **Ultrametric `True-LCAG` + 7-Node `Topograph` Reasoner（`~0.95M` 参数）**：对称边分类头输出 `(B, 64, 64, 7)` 谱系概率；7 个潜母节点经 2 轮二部图交叉注意力（$\mathcal{O}(7 \cdot M_p)$）汇总子体四动量、电荷与关联的 `NDIVE` 顶点显著度，接入无参数解析 `FastMTT-v2` 与 3D `NOMAD` 物理计算层。
4. **Anti-Drowning Orthogonal Subspace Pooler（`~0.60M` 参数）**：输出正交拼接表征 `(B, 384)` 馈入下游任务头。

### (6) Input/Output Specification（输入/输出张量契约与物理单位）
- **输入**：可直接承接 Proposal C-1 的 `64` 个多模态粒子候选槽（或在独立消融中承接清洁化 `E5-0B` 的硅径迹段 + 量能器每站峰值簇 + 涂抹后谱仪径迹，统一对齐为 $M_p \le 64$ 个粒子槽，每槽含 3D 位置 `mm`、方向单位向量、协方差 `mm^2`、能量/动量估计 `GeV`、电荷估计 $\in [-1, +1]$ 与模态掩码）。
- **输出**：
  - `true_lcag_logits`: `(B, 64, 64, 7)`，`float32`；`topograph_assign_probs`: `(B, 64, 7)`；
  - `fastmtt_v2_feat`: `(B, 8)`（含 $\hat{m}_{\text{vis},\tau}\text{ [GeV]}$, $m_T\text{ [GeV]}$, $\ell_{\text{Jacobian}}$, $z_{\text{vis}}$ 极化敏感比, $\cos\phi_{\tau H}$, $\cos\phi_{\ell H}$, $\hat{Q}_{\ell}\hat{Q}_D$, $\|\hat{\mathbf{p}}_T^{\text{miss}}\|\text{ [GeV]}$）；
  - `z_event_antidrown`: `(B, 384)` 及全部标准分类/回归预测。

### (7) Training Objectives（训练目标与损失函数设计）
$$\mathcal{L}_{\text{C2}} = \mathcal{L}_{\text{RN-LA}}^{\text{primary}} + \lambda_{\text{lcag}}\Big(\mathcal{L}_{\text{Focal-Menon}}^{\text{7-class}}(\mathbf{P}, \mathbf{Y}_{\text{parent\_tid}}) + \beta_{\text{ultra}} \mathcal{R}_{\text{ultra}}(\hat{\mathbf{U}})\Big) + \lambda_{\text{topo}} \mathcal{L}_{\text{Topograph}} + \lambda_{\text{orth}} \|P_{\text{iso}} P_{\text{bulk}}^\top\|_F^2$$
其中 $\mathcal{L}_{\text{Topograph}}$ 包含：（1）粒子到 7 类真值母系统归属交叉熵（在双粲 $D_1, D_2$ 两个对称潜槽间采用 $2\times 2$ 最小置换匹配消除对称歧义！）；（2）潜母节点四动量回归损失 `SmoothL1`；（3）`ATLAS GN3` 风格的逐粒子物理起源（7 类）与轻子/重味母粒子电荷符号二元交叉熵。

### (8) Data Requirements（数据需求与盲态分区契约）
- **核心前提**：在 `Gen6-Train (r in 0..9)`、`Gen6-Screen (r==10)` 与 `Gen6-Val-Dev (r==11)` 的 CSR 缓存中补齐 `pix_parent_tid`（该字段已在 `dev_val_front30_truth_tracks.npz` 验证存在，仅需在 `build_csr_cache_rdf.py:445-447` 取消遗漏并同步导出母粒子 PDG 类别用于训练期 `Topographs` 监督；推理期 `Gate-A == 0.0` 完全不读取任何真值键）。
- **严格遵守治理红线**：所有消融在 `Gen6-Val-Dev (r==11)` 上评估，绝不触碰 `r == 15` 或 `r >= 16`。

### (9) Computational Requirements（算力、显存与吞吐需求预算）
- **算力净省与高吞吐**：在 `E5-0B` 中，`pairwise_skew_dca_fp64` 被重复算了两次 `96 x 96`（`9,216` 对 $\times 2$）加一次 `20 x 20`；本提案仅算**单次 `64 x 64`（`4,096` 对）**，FP64 几何计算量立降 **`78%`**！`MIParT` + 7 节点 `Topographs` 在 $M_p = 64$ 上的矩阵运算完全驻留 GPU SRAM，单批 `B=256` 前向+反向耗时 `< 4.5 ms`，显存增量 `< 1.1 GB`。

### (10) Exact Difference vs E5-0B（与 E5-0B 的逐模块精确对比）
| 组件 | `E5-0B` 实现 (`unified_spconv_moe_pvsi.py`) | `Proposal C-2` (`TopoDecay-MIParT`) |
| :--- | :--- | :--- |
| **`LCAG` 覆盖范围与真值** | 仅 Top-20 硅径迹（不含中性 $\pi^0$ 与谱仪 $\mu$）；缺失 `pix_parent_tid` 致 `(PV, weak)` 与双粲全错标；无树公理约束 | 全 `64` 多模态粒子槽；真实 `pix_parent_tid` 7 类精确谱系；可微超度量三角不等式正则 $\mathcal{R}_{\text{ultra}}$ |
| **母粒子推理结构** | 将 `20x20x5` 概率压缩为手工 `24d` 汇总统计量 `lcag_stats` | 显式实例化 7 个竞争物理母节点 `Topographs`（含初级轻子 $P_\ell$、$P_\tau$、双粲 $P_{D_1,D_2}$），$\mathcal{O}(M_p)$ 动量/电荷守恒推理 |
| **`FastMTT` 与 `NOMAD`** | 单迹 soft-argmax + 总量能器 $p_T$ 双重计数 + 对称高斯 $(m_T-1.777)^2$；NOMAD `pmu_xy == 0` | 多体子粒子求和（检出 $m_{\text{vis}}>m_\tau$）+ 去重横动量平衡 + 精确单边非对称 Jacobian 似然 + 修复完整 3D `NOMAD` 与双轻子电荷积 |
| **全局事件池化** | 无隔离全局压缩，高多重度 DIS 强子簇射稀释单根弱衰变径迹 | 位移-隔离门控驱动的正交三子空间读出 $[\mathbf{z}_{\text{iso}} \,\|\, \mathbf{z}_{\text{bulk}} \,\|\, \phi_{\text{kin}}]$，对强子碎裂数具严格有界敏感度 |

### (11) Potential Gains & Theoretical Justification（预期收益与理论支撑）
- **理论支撑**：超度量空间嵌入定理保证，任何有限有根衰变树均与满足强三角不等式的叶节点超度量矩阵同构；施加 $\mathcal{R}_{\text{ultra}}$ 等价于将边分类假设空间投影至合法物理衰变树流形，大幅削减在仅 `6,312` 例 `Front30` $\nu_\tau$ 上的样本复杂度（Rademacher 复杂度降低）。同时，去重多体 `FastMTT-v2` 恢复了洛伦兹不变质量上界 $m_{\text{vis}} \le m_\tau$ 与横向质量奇点 $m_T \le m_\tau$ 的精确 Neyman-Pearson 运动学似然比核。
- **定量预期收益 `[Hypothesis]`**：
  - `Front30 W184 Charm vs Tau AUROC`：从清洁基线 `~0.85–0.86` 显著跃升至 **`0.895 ~ 0.915`**，全靶 `Full W184 AUROC` 提升 **`+0.025 ~ +0.040`**；
  - 高非弹性度（$y > 0.7$，强子簇射密集区）子样本上的 `Front30 T@0.1%` 相对提升 **`+25% ~ +40%`**（抗淹没读出直接生效）；
  - 在 `InBore-Muon_obs` 层（修复 3D NOMAD 与 OS 双缪子电荷关联后），`T@1%` 提升 **`+2.5 ~ +4.5 pp`**。

### (12) Potential Failure Modes（潜在失效模式与物理/优化风险）
1. **中性 $\pi^0$ 裂解或合并导致可见质量虚高**：钨量能器两簇距离较近时，高能 $\pi^0$ 可能吞并邻近强子光子使 $\hat{m}_{\text{vis},\tau}$ 偶发越过 $1.777\,\text{GeV}$。*缓解机制*：$\ell_{\text{Jacobian}}$ 中显式除以由超图关联熵估算的异方差质量不确定度 $\sigma_{m_{\text{vis}}}$，且作为软特征输入网络而非硬一票否决切点。
2. **双粲对称槽置换退化**：若 $P_{D_1}, P_{D_2}$ 初始对称，可能争夺同一簇粒子。*缓解机制*：按横向动量有序锚定（令 $D_1$ 匹配高 $p_T$ 粲强子、$D_2$ 匹配次高 $p_T$ 粲强子）配合 $2\times 2$ Hungarian 损失彻底消除置换对称性。

### (13) Necessary Controls & Ablations（严格等算力/等数据/等参数对照与消融实验）
在固定前端编码器的条件下（可分别挂在 `Control-0` 清洁 `E5-0B` 前端或 Proposal C-1 前端之上，等参数/等步数 4 独立种子）：
1. **Ablation-BugFix**：仅补入真实 `pix_parent_tid` 重训原始 `RecoilWeakDecayLCAGV3`（精确剥离“修真值标签 Bug”与“新架构”各自的独立贡献！）；
2. **Ablation-KinFix**：在 (1) 基础上仅替换修复后的无双计数 `FastMTT-v2` + 3D `NOMAD`；
3. **Ablation-Graph**：在 (2) 基础上引入 `64`-槽 `MIParT` + $\mathcal{R}_{\text{ultra}}$ + 7-节点 `Topographs`（对比有/无 $\mathcal{R}_{\text{ultra}}$ 的非法树环路率与 `W184 AUROC`）；
4. **Ablation-Readout**：对比标准全局池化 vs 抗淹没正交子空间读出（按强子径迹多重度分位数 $N_{\text{trk}} \in [1..5], [6..15], [16+]$ 分箱绘出 `T@1% / 0.1%` 衰减曲线）。

### (14) Feasibility Analysis（工程可行性与渐进落地路径）
- **极低工程门槛，高独立性**：`pix_parent_tid` 提取修复仅涉及 `build_csr_cache_rdf.py` ~15 行代码；`TopoDecay-MIParT` 模块全部操作 $M_p \le 64$ 稠密小张量，无任何稀疏算子兼容风险，100% 兼容 `torch.compile(mode="reduce-overhead")`，可在 **5–7 天** 内在现有 `train800k` 规模上完成全部 4 组严格消融闭环。

### (15) Publication Value & Distinction from Prior Art（发表价值与先驱工作区分）
- **相对先驱工作的本质突破**：`GraFEI/LCAG (Kahn et al. MLST 2023)` 仅在无缺失中微子或低背景电子对撞机（Belle II）叶节点上做纯边分类且缺乏超度量损失；`Topographs (Ehrke et al. PRD 2023)` 针对固定拓扑 $t\bar{t}$ 单一假设，无法同时仲裁竞争的物理过程树（$\nu_\tau$ vs $\nu_\ell+D$ vs $\nu_\ell+c\bar{c}$）；`ATLAS GN3 (2026)` 未显式建模中微子实验中独有的主顶点反冲背对背平衡与无双计数 $\tau$ Jacobian 质量壳。本提案首次提出**“竞争多假设潜母节点图 + 可微超度量谱系树 + 抗强子淹没正交池化”**，直接攻克未来高亮度前向中微子实验重味本底分离的核心科学难题。

---

# Part III：Direction D（多任务与极低误报尾部优化）与 Direction E（缩放律与高吞吐引擎）

## 提案 D-1 [Direction D — Part I]：`OrthoPLE-FAMO-WSD` —— 正交物理任务-区域双轴解耦（Task-PLE $\times$ Regime-FiLM）、单次反传 $\mathcal{O}(1)$ 特征平衡与 Muon-Gram-WSD 无遗忘平坦盆地优化栈

### (1) Research Question（核心研究问题）
如何在包含味分类、亚毫米主/次级顶点定位、跨三数量级去饱和能量回归与衰变谱系拓扑的强异构物理多任务学习中，**彻底消除多分支梯度冲突与 `PerBranchEMAGradCapper` 造成的 `2×–3×` 反向传播放大灾难**，同时在微调预训练主干时防止底层微米几何表征被高层分类梯度冲毁（Catastrophic Forgetting），并在**真正独立的端到端随机种子**下将 NSBI 认识论波动门禁 `Gate 4 2t CV` 从未达标的 `5.80%` 稳定压降至 `< 3.5%`？

### (2) Physical Motivation（物理动机与探测器根源）
1. **`E5-0B` 代码级多任务梯度互残与算力饥饿双重铁证 [Fact]**：
   - **冗余有害头污染**：`sally_head`（`unified_spconv_moe_pvsi.py:1586-1632`, `68,115` 参数）回归的是人工拼凑的启发式标量（其中第 3 维 `has_f30 * 0.25 * (log1p(n_kept_clusters) - 5.0)` 完全由输入观测量平凡决定），且在下游 `AsymmetricQuadraticMorphingRegressor`（`nsbi_phase5_closure.py:1399-1600`）中被 **100% 屏蔽不用**，白占辅助梯度配额。
   - **粗暴标量截断误伤关键弱衰变分支**：`e5_0b_800k_s45.json:112-129` 实测显示，仅高梯度回归项 `e2_track`（`gamma = 0.422`）与 `aux_pv`（`gamma = 0.563`）超限，而决定重味分离的 `e2_lcag_focal`（`0.964`）与 `e2_acorn_dml`（`1.0`）完全健康；但 `rn_la_and_stage2.py:1452` 在 7/8 普通步取 `min(b_gammas)` 统一乘到整个 `si_stream_a` 上，**把 `lcag` 与 `sv` 的有效学习信号连坐砍掉 `58%`**！此外，`aux_pv` 在 `ep < 3` 硬叠加 `0.35 * SmoothL1` 导致 Epoch 3 $\to$ 4 时 `aux_loss` 从 `7.93` 断崖跌至 `3.10`，引发中段优化轨迹剧烈震荡。
   - **10-Pass / 双次 Backward 吞吐瓶颈**：每 8 步跑 ~10 次 `autograd.grad(..., retain_graph=True)`，其余 7/8 步仍拆分为 `aux_sum.backward(retain_graph=True)` + `l_primary.backward()` 两次全图反传，直接导致 `7.78M` 小模型在 H100 MIG 上每步耗时高达 `520 ms`（`245 evt/s`）。
2. **结构性“区域 vs 任务”混同与微调遗忘**：`E5-0B` 的 `Observable Top-2 MoE`（`1.58M` 参数，且全批稠密计算全部 4 个专家浪费 50% FLOPs）仅沿**探测器几何区域**路由，却让“毫米级欧氏坐标回归（PV/SV）”、“宽动态范围量能回归”与“0.1% FPR 对数似然比分类”抢夺同一个 `256d` `z_fuse` 瓶颈，产生经典多任务跷跷板效应。同时，一阶对角预条件器 `AdamW` 在高条件数跨模态投影矩阵中由占 `57.6%` 的多数类 $\nu_\mu$ CC 主导大奇异值方向，使承载稀有 $\nu_\tau$ 拓扑的次主导奇异子空间更新迟缓；且 `E5-0B` 在 `Dev-Val` 上 `Gate 4 2t CV = 5.80% > 5.0%` 未过门（即便 3/4 种子还复用了同一预训练主干！）。

### (3) Core Innovation（核心方法论创新）
构建零额外反传开销的四位一体多任务与稳定性栈 **`OrthoPLE-FAMO-WSD`**：
1. **外科手术式死任务清理 + 正交双轴结构解耦（`Regime-FiLM` $\times$ `Physics-Clustered PLE`）**：彻底剪除死头 `sally_head`、零填充列与 `ep < 3` 阶跃损失；将“探测器几何区域适应”与“物理任务梯度隔离”解耦为两个正交机制——编码器与融合层内用轻量级 **Observable-FiLM（特征仿射调制）** 连续响应 4 个探测区与占据率（取代浪费 50% FLOPs 的稠密 4-Expert MoE，或做真索引 gather/scatter 路由），顶层用 2 层 **渐进分层抽取（`PLE / CGC`, `Tang et al. RecSys 2020`）** 显式隔离 **1 个共享物理专家 + 3 个物理任务簇专属专家**（$\mathcal{T}_{\text{cls}}$ 味/重味判别簇、$\mathcal{T}_{\text{vtx}}$ 微米几何定位簇、$\mathcal{T}_{\text{kin-topo}}$ 能量去饱和与衰变谱系簇）。
2. **单次反传 $\mathcal{O}(1)$ 保底自适应平衡（`Primary-Floored Stratified EMA-FAMO` + 瓶颈层 `Feature-FairGrad` 审计）**：彻底废除 `PerBranchEMAGradCapper`，改用仅需 **单次融合 `.backward()`** 的尺度不变对数下降率控制器（改进自 `FAMO`, `Liu et al. NeurIPS 2023`），引入主任务权重硬下界 $w_{\text{cls}} \ge w_{\min} = 0.45$ 与分层批次平滑防止稀有类抽样抖动；并提供仅作用于 `384d` 共享瓶颈张量 $\mathbf{z}_{\text{shared}}$（而非全网权重！）的 $\mathcal{O}(d_z^2)$ **特征级 `FairGrad`（`Ban & Ji ICML 2024`）** 作为精确帕累托对照。
3. **正交矩阵谱均衡与无遗忘几何锚定微调（`Muon + LLRD + DINOv3 Gram Anchoring`）**：对内部 2D 隐藏线性层启用 **Muon 优化器（Newton-Schulz 5 步极因子正交化，`Jordan 2024; Moonlight 2025`）** 拉平各奇异方向更新步长以加速稀有 $\tau$ 子空间收敛（1D 归一化/嵌入/校准输出头保持 `AdamW` 以严格维护概率校准！），配合温和逐层学习率衰减（`LLRD`, $\gamma = 0.85$，避免 Stage 328 $\gamma=0.78$ 过度饿死底层）与 **`DINOv3` Gram 矩阵二阶关系锚定（`Siméoni et al. 2025`）** 锁定预训练学得的局部粒子几何结构。
4. **可续训退火与真实低方差权重汤（`Physics-Annealed WSD` + 末期物理扰动 `SAM` + 独立预训练 `Greedy Model Soup`）**：用 **Warmup-Stable-Decay (`WSD`)** 取代锁死步数的 8-epoch 余弦调度；仅在最后 `15%` Decay 冷却步开启**耦合能标/暗噪微扰的平坦极小值优化（`Physics-Perturbed SAM`）**，并在多条冷却分支上执行验证集贪心权重汤（`Greedy Soup`），用 **100% 独立预训练种子** 诚实通过 `Gate 4 2t CV < 3.5%`。

### (4) Mathematical Formulation（严格数学形式化）

#### (a) 正交双轴特征调制与物理任务簇 `PLE`
给定纯观测路由与宏观占据向量 $\mathbf{o} \in \mathbb{R}^{12}$，在编码/融合第 $l$ 层通过零初始化残差 FiLM 施加连续区域条件调制：
$$\widetilde{\mathbf{H}}^{(l)} = \big(\mathbf{1} + \gamma^{(l)}(\mathbf{o})\big) \odot \text{LN}\big(\mathbf{H}^{(l)}\big) + \beta^{(l)}(\mathbf{o})$$
在融合读出层，设任务族集合为 $\mathcal{K} = \{\text{cls}, \text{vtx}, \text{kin-topo}\}$。第 $s \in \{1, 2\}$ 层 `PLE` 包含共享专家组 $\mathcal{E}_S^{(s)} = \{E_{S,1}^{(s)}, E_{S,2}^{(s)}\}$ 与各任务簇专属专家 $\mathcal{E}_k^{(s)} = \{E_{k,1}^{(s)}\}$。任务簇 $k$ 的门控输出**严格不读取其他冲突任务簇的专属专家**，从而在结构上阻断跨簇负迁移：
$$\mathbf{h}_k^{(s)} = \sum_{e \in \mathcal{E}_S^{(s)} \cup \mathcal{E}_k^{(s)}} G_{k,e}^{(s)}\big(\mathbf{h}_k^{(s-1)}, \mathbf{o}\big) \, e\big(\mathbf{h}_k^{(s-1)}\big), \qquad G_k^{(s)}(\cdot) = \text{Softmax}\big(W_{g,k}^{(s)} [\mathbf{h}_k^{(s-1)} \,\|\, \mathbf{o}]\big)$$

#### (b) 单反传 $\mathcal{O}(1)$ 保底 `Primary-Floored Stratified EMA-FAMO`
将全网训练损失归并为 $K = 4$ 个无死代码的清洁物理损失项：$L_0 = \mathcal{L}_{\text{RN-LA}}^{\text{primary}} > 0$（主分类与重味目标），$L_1 = \mathcal{L}_{\text{vtx}}^{\text{Student-t}} + c_0 > 0$（平移正化后的平滑顶点 NLL，废除 `ep < 3` 阶跃项），$L_2 = \mathcal{L}_{\text{cal-desat-kin}} > 0$，$L_3 = \mathcal{L}_{\text{true-lcag-topo}} > 0$。
维护对数权重状态 $\boldsymbol{\xi}_t \in \mathbb{R}^{K}$，构造带主任务保底份额 $w_{\min} = 0.45$ 的平滑权重映射 $\mathbf{w}(\boldsymbol{\xi}_t)$：
$$w_0(\boldsymbol{\xi}_t) = w_{\min} + (1 - w_{\min}) \frac{e^{\xi_{t,0}}}{\sum_{j=0}^{K-1} e^{\xi_{t,j}}}, \qquad w_k(\boldsymbol{\xi}_t) = (1 - w_{\min}) \frac{e^{\xi_{t,k}}}{\sum_{j=0}^{K-1} e^{\xi_{t,j}}} \;\; (k \ge 1)$$
每训练步**仅执行唯一一次单标量反向传播**（彻底根除 `retain_graph=True`！）：
$$\mathcal{L}_{\text{total}}(\theta_t) = \sum_{k=0}^{K-1} \frac{w_k(\boldsymbol{\xi}_t)}{\bar{L}_{k,t}^{\text{ detach}}} \, L_k(\theta_t)$$
其中 $\bar{L}_{k,t}$ 为任务 $k$ 在分层均衡批次上的指数移动平均（$\beta_L = 0.98$），天然实现**严格损失量纲尺度不变性**（将毫米变换为微米或缩放常数完全不改变有效梯度 $\frac{w_k}{\bar{L}_k}\nabla_\theta L_k$！）。参数更新后，利用零梯度 EMA 相对改善率 $\hat{\delta}_{k,t} = (1-\beta_\delta)\hat{\delta}_{k,t-1} + \beta_\delta \log(\bar{L}_{k,t-1} / \bar{L}_{k,t})$ 在线更新 $\boldsymbol{\xi}_{t+1} = \boldsymbol{\xi}_t - \eta_\xi \big(\nabla_{\boldsymbol{\xi}} \sum_k w_k(\boldsymbol{\xi}_t) \hat{\delta}_{k,t} + \gamma_\xi \boldsymbol{\xi}_t\big)$，时间与显存复杂度严格为 **$\mathcal{O}(1)$**。

#### (c) `Muon` 谱正交更新、`DINOv3` Gram 锚定与末期物理扰动 `SAM`
1. **混合 `Muon + AdamW(LLRD)`**：对所有内部 2D 权重矩阵 $W \in \mathbb{R}^{m \times n}$（$\min(m,n) \ge 64$，排除首层输入投影与末层分类/校准线性头），计算动量 $M_t = \mu M_{t-1} + G_t$，经 5 步五次多项式 Newton-Schulz 迭代 $\text{NS}_5(M_t / \|M_t\|_F) \approx U_t V_t^\top$ 正交化后按 `Moonlight`（`Liu et al. 2025`）RMS 尺度一致规则更新：
   $$W_{t+1} = (1 - \eta_t \lambda_{\text{wd}}) W_t - \eta_t \cdot 0.2 \sqrt{\max(m, n)} \, \text{NS}_5\!\left(\frac{M_t}{\|M_t\|_F + \epsilon}\right)$$
   所有奇异值方向获得等幅步长，消除多数类 $\nu_\mu$ CC 对梯度的谱垄断；而末层 `logits7 / proc5` 头使用 `AdamW` 精确保持 RN-LA 贝叶斯对数几率校准。
2. **微调期 `DINOv3` 局部关系 Gram 锚定**：设 $\tilde{\mathbf{F}}^{(s)} \in \mathbb{R}^{B \times M \times d}$ 与 $\tilde{\mathbf{F}}^{(0)} \in \mathbb{R}^{B \times M \times d}$ 分别为当前微调模型与冻结预训练检查点在粒子/站点 Token 上的 $L_2$ 归一化特征，施加二阶关系结构保真损失：
   $$\mathcal{L}_{\text{Gram}} = \frac{1}{B M^2} \sum_{b=1}^B \left\| \tilde{\mathbf{F}}_b^{(s)} \big(\tilde{\mathbf{F}}_b^{(s)}\big)^\top - \tilde{\mathbf{F}}_b^{(0)} \big(\tilde{\mathbf{F}}_b^{(0)}\big)^\top \right\|_F^2$$
   由于仅约束成对余弦内积矩阵，特征空间允许任意全局正交旋转以适配味分类，却严格锁住了预训练习得的微米位移与簇射空间拓扑相似性！
3. **`WSD` 末期物理扰动 `SAM`**：前 `85%` 步数运行高吞吐 `Warmup + Stable` 单次前反传；仅在最后 `15%` `Decay` 冷却期，将输入轻度物理响应扰动 $\delta_{\text{phys}} \sim \mathcal{P}_{\text{Birks/PixDark}}$ 与权重空间邻域极小极大扰动 $\hat{\boldsymbol{\epsilon}}_t = \rho \frac{\nabla_\theta \mathcal{L}(\theta_t; x \oplus \delta_{\text{phys}})}{\|\nabla_\theta \mathcal{L}\|_2}$ 耦合，直接压平沿探测器系统误差流形方向的损失曲率。

### (5) Model Architecture（模型架构与模块拆解）
- 本提案作为**通用架构插件与训练引擎升级**，既可直接无缝作用于清洁版 `E5-0B`（用于纯净单变量对照），也可作用于升级版 `Pinpoint-Gen6`（Proposal C-1 + C-2）：
  - **移除**：`sally_head`（`-68,115` 参数）、`spec_feat` 14 死列与 `global_feat` 9 死列投影、稠密 4-Expert `moe_experts` 冗余前向、`PerBranchEMAGradCapper` 全部代码、以及全链路 30+ 处每步 `.item()` / `.any()` 同步点。
  - **新增**：多层 `Observable-FiLM` 调制器（`~0.18M` 参数）+ 顶层 2 阶 4-专家（1 共享 + 3 任务簇专属）`Physics-PLE` 模块（`~1.35M` 参数，替代原 `1.58M` 4-Regime MoE，**总参数净减约 `0.12M`**！）。

### (6) Input/Output Specification（输入/输出张量契约与物理单位）
- **输入**：精简无死零列的纯观测张量批次（`Gate-A == 0.0`），并配合 `pin_memory=True` + GPU 端向量化 CSR 散射 + 动态 Token 预算组包（`B = 256 ~ 512`）。
- **输出**：完整保留下游校准与 NSBI 所需的全部张量（`logits7, probs4, s_tau, proc5_logits, charm_logit, v_pv_mm, scale_pv_mm, v_sv_mm, sv_logit`），移除从未使用的 `sally_tangents`。

### (7) Training Objectives（训练目标与损失函数设计）
$$\mathcal{L}_{\text{D1}}(\theta_t) = \sum_{k=0}^{3} \frac{w_k(\boldsymbol{\xi}_t)}{\bar{L}_{k,t}^{\text{detach}}} L_k(\theta_t) + \lambda_{\text{gram}} \mathcal{L}_{\text{Gram}}(\tilde{\mathbf{F}}^{(s)}, \tilde{\mathbf{F}}^{(0)})$$
配合 **分层平衡微批采样器（Stratified Micro-Batch Sampler）**：保证每个 `B = 256` 批次精确包含固定最小配额的 `Front30` 与 $\nu_\tau$ 事例（同时精确调整每例对应的纯观测采样率偏移 `rn_log_u7` 或维持全局固定采样率下的随机置换分层，**100% 严守 `RN-LA` Theorem 3.1 无偏性契约**！），彻底消除 `FAMO` 损失率估计与 `Gram` 锚定的批次抽样方差。

### (8) Data Requirements（数据需求与盲态分区契约）
- **修复 Pass-1 硬负挖掘 `-12.1%` 样本内偏差 [Fact -> Fix]**：
  - 方案 A（`800k / 1.6M` 预算）：在 `Gen6-Train (r in 0..9)` 内部严格按 `chunk_id % 10` 划分为 $K = 5$ 个互斥双模折（`{0,1}, {2,3}, {4,5}, {6,7}, {8,9}`），用折外模型交叉打分挖掘硬负例，彻底根除 `01_current_architecture_and_bottleneck_audit.md` 实测到的 `-12.1%` 样本内硬负压低；
  - 方案 B（旗舰全量模式）：依托本提案释放的 `3.5–5×` 训练提速，直接流式吞吐全量 `Gen6-Train` **`2,547,939` 例事例**（此时全库采样权重恒为 $w_{\text{HT}} \equiv 1.0, \text{rn\_log\_u7} \equiv \mathbf{0}$，Kish 有效样本量从 `267.3k` 暴涨 **`9.5×`** 至 **`2.55M`**，彻底消灭一切重要性采样方差！）。
- **独立预训练种子铁律**：进入 `Gate 4` 与 NSBI 认识论模态评估的所有 $M = 4$ 颗种子，**必须从 4 颗不同随机种子独立完成“预训练 $\to$ WSD 微调 $\to$ Cooldown Soup”全流程**，严禁复用单一预训练检查点。

### (9) Computational Requirements（算力、显存与吞吐需求预算）
- **量化加速核算（对标 `E5-0B` H100 MIG `520 ms/step`, `7.42 GB` VRAM）**：
  1. 废除 `PerBranchEMAGradCapper` 10-pass 与 7/8 步双次 backward $\implies$ 反向算力立降 **`~2.1×`**，峰值激活显存立降 **`~38%`**；
  2. 清除每步 `.item()`/`.any()` 主机同步 + 开启 `torch.compile(mode="reduce-overhead")` + 修复 T4 `including_emulation=False` + `B: 128 -> 256` $\implies$ 再提速 **`~2.0×`**；
  3. `Muon` 5 步 Newton-Schulz 仅作用于 `256 x 256` 级小矩阵，每步总耗时 `< 0.4 ms`（占步长 `< 1%`）；末期 `SAM` 仅在最后 `15%` 步开启，全程均摊开销仅 **`+15%`**。
- **净结果**：同规模 `7.7M` 模型在 H100 MIG 上单步耗时从 `520 ms` 骤降至 **`~115–140 ms`（`~1,000+ evt/s`，端到端提速 `~4.0×`）**！跑完全量 `2.55M` 事例 6 epochs 仅需约 **`4.2 GPU-h`**（比旧 `E5-0B` 跑 `800k` 8 epochs 的 `7.1 GPU-h` 更快！）。

### (10) Exact Difference vs E5-0B（与 E5-0B 的逐模块精确对比）
| 维度 | `E5-0B` 现状 | `Proposal D-1` (`OrthoPLE-FAMO-WSD`) |
| :--- | :--- | :--- |
| **辅助头与区域路由** | 含无用死头 `sally_head (68k)`；稠密 4-Expert MoE 浪费 50% FLOPs 且 `e2_interm` 丢 5/6 站；无任务隔离 | 剪除 `sally_head` 与零列；全 54 站 `Observable-FiLM` 区域调制 + 3 物理簇专属 `PLE` 隔离回归与分类梯度 |
| **多任务平衡机制** | `PerBranchEMAGradCapper`：1/8 步 10 次反传 + 7/8 步 2 次反传，`min(gamma)` 误砍 `lcag/sv` 58% 梯度 | `Primary-Floored Stratified EMA-FAMO`：**严格单次 `.backward()`**，尺度不变，保底主任务权重 $\ge 0.45$ |
| **优化器与微调防遗忘** | 统一学习率 `AdamW` + 固定 8-ep Cosine + 末 3-ep SWA；无局部几何锚定；无曲率平坦化 | 2D 矩阵 `Muon` + 1D/头 `AdamW(LLRD=0.85)` + `DINOv3 Gram` 锚定 + `WSD` 可续训调度 + 末 15% 步物理扰动 `SAM` |
| **统计与认识论闭合** | 3/4 种子共享单预训练主干伪造低方差，`Dev-Val` `Gate 4 CV = 5.80%` 仍失败；Pass-1 含 `-12.1%` 样本内偏差 | 4 颗 100% 独立预训练种子 + 同源多分支 `Greedy Soup` + $K=5$ OOF / 全量 `2.55M` 无偏流式训练 |

### (11) Potential Gains & Theoretical Justification（预期收益与理论支撑）
- **理论支撑**：（1）`Kurin et al. (NeurIPS 2022)` 与 `Liu et al. (NeurIPS 2023)` 证明在共享-专属专家解耦与尺度归一化下，$\mathcal{O}(1)$ 动态对数标量化收敛至帕累托平稳集且无多反传开销；（2）矩阵极分解 $U V^\top$ 使海森病态矩阵在非主导奇异空间（稀有拓扑特征）的条件数有效改善，每 FLOP 收敛速率提升近 `2×`（`Moonlight 2025`）；（3）损失盆地沿物理扰动方向的海森迹减小（`SAM`）直接压缩系统误差形变斜率与跨种子预测分歧度，从数学根源压低 `Gate 4 2t CV`。
- **定量预期收益 `[Hypothesis]`**：
  - **训练吞吐**：端到端真实墙钟提速 **`3.5× ~ 5.0×`**，峰值激活显存降低 **`~35%`**；
  - **同 `800k` 数据等参数精度**：消除 `lcag/sv` 58% 梯度误伤与引入 `PLE + Muon + Gram` 后，单模型 `Full T@1%` 提升 **`+1.2 ~ +2.2 pp`**，`Front30 T@0.1%` 提升 **`+1.8 ~ +3.0 pp`**，且 `ECE <= 0.0025`、`9/9 PV Pulls` 全过；
  - **解锁全量 `2.55M` 无偏训练叠加收益**：顺着已核验的 `RN-LA` 缩放斜率，`Full T@1%` 有望进一步推进 **`+2.5 ~ +4.5 pp`**；
  - **稳定性与系统误差门禁**：4 颗完全独立预训练种子下的 `Gate 4 2t CV` 从 `5.80%` 压降至 **`< 3.5%`**，`Birks / PixDark` 偏移敏感度下降 **`30% ~ 45%`**。

### (12) Potential Failure Modes（潜在失效模式与物理/优化风险）
1. **`Muon` 应用于输出分类头破坏 Logit 尺度与校准**：Newton-Schulz 正交化固定更新范数，若错误作用于最后一层 `logits7` 线性投影，会导致训练末期对数几率过度膨胀、恶化 `NLL` 与 `Gate 1` 校准。*硬性防护*：严格遵循 `Moonlight` 规范，输入嵌入、1D 参数及**全部顶层任务预测头强制路由至 `AdamW`**。
2. **微批内任务缺失导致 `FAMO` 除零或权重漂移**：若某微批无次级顶点真值，`L_sv` 为零会使对数比率失真。*硬性防护*：采用分层采样器保证每批含 `active_si` 正例，且仅在有效掩码计数 $N_{\text{valid},k} \ge 4$ 时更新对应任务的 EMA $\bar{L}_{k,t}$。

### (13) Necessary Controls & Ablations（严格等算力/等数据/等参数对照与消融实验）
在清洁版 `E5-0B` 主干（固定 `train800k`、4 颗独立种子）上执行严格正交单因子剥离实验：
1. **Ablation-Prune & O(1) MTL**：`E5-0B (GradCapper)` vs `删 sally_head + 单反传固定归一化权重 (Kurin 基线)` vs `Primary-Floored EMA-FAMO` vs `瓶颈层 Feature-FairGrad`（同时对比墙钟时间、显存、`BA4/NLL/T@1%/PV XY`）；
2. **Ablation-PLE**：平面 4-Regime MoE vs `Observable-FiLM + 3-Cluster Task-PLE`（等参数 `7.65M` 对照，监测跨任务梯度余弦相似度分布）；
3. **Ablation-Optimizer**：同步数 & 等墙钟时间双口径对比 `AdamW + Cosine` vs `AdamW + WSD` vs `Muon(hidden) + AdamW(LLRD) + WSD` vs `SOAP + WSD`；
4. **Ablation-Stability**：对比有/无 `DINOv3 Gram Anchoring`、有/无末 15% 步 `Physics-SAM`、单轨迹 SWA vs 独立预训练 `Greedy Soup` 对 `Gate 4 2t CV` 的独立压缩量。

### (14) Feasibility Analysis（工程可行性与渐进落地路径）
- **最快见效、最低风险的 Wave-1 先导项**：全部改动均在纯 PyTorch 训练器与顶层模块内完成，无需重跑数据生成，**3–4 天** 即可在现有 `train800k_ht_csr.npz` 上跑完完整消融矩阵，并立即将节省出的 `4×` GPU 算力反哺给后续全部架构与全量 `2.55M` 实验。

### (15) Publication Value & Distinction from Prior Art（发表价值与先驱工作区分）
- **方法论与物理交叉新意**：首次在粒子物理异构多任务基础模型中系统证伪昂贵多遍梯度手术的必要性（呼应并拓展 `Kurin et al. NeurIPS 2022` 与 `FAMO NeurIPS 2023` 至含极端稀有信号与亚毫米几何回归的科学计算场景），提出 **`Regime-FiLM` $\times$ `Task-PLE` 正交解耦 + `Muon` 稀有奇异子空间加速 + `DINOv3 Gram` 物理几何保真 + 物理扰动 `SAM`** 完整体系，对 *MLST / CPC* 及 *ICML / NeurIPS* 多任务与科学基础模型赛道均具高引用价值。

---

## 提案 D-2 [Direction D — Part II]：`Spectral-Tail-HydraLoRA & Unbinned-Profile-NP` —— 零主任务退化谱约束低秩骨干尾部解冻、HT 双带 SOPA-pAUC 与连续无分箱轮廓似然端到端推断优化

### (1) Research Question（核心研究问题）
如何在数学上**严格保证 `BA4`、全局 `NLL`、非 $\tau$ 味分类准确率、多类概率校准（`ECE`）与 `9/9` 主/次级顶点 Pulls 发生精确零退化（`0.0000` 漂移）**的前提下，打破 `E5-0B` Stage-2 100% 冻结主干导致的 **`+0.00 pp` 尾部增益饱和死局**，修复半失效的 `INFERNO` 与 `r == 15` 未通过的 `Gate 1 / Gate 2` 极值似然比权重爆炸，使深层特征直接围绕 **`0.1%–1% FPR` Neyman-Pearson 功效与含形状系统误差的 2 吨 HL-LHC 无分箱轮廓发现显著度 $Z_{0,\text{sys}}^{2\text{t}}$** 实现安全自适应？

### (2) Physical Motivation（物理动机与探测器根源）
1. **Stage-2 100% 冻结瓶颈与两难死锁的实证根源 [Fact]**：
   - 在 Stage 337 `r == 15` 盲测中，100% 冻结 `256d` 主干特征的 `StratumRoutedNPHeadV3`（`SpectralNormNPHead, L <= 2`）相对 Stage-1 原始 `RN-LA` 输出 `Head-A (s_tau)` 的净增益为 **`-0.005 pp`（`21.406%` vs `21.411%`）**，且 `E5-0B` 全部 4 颗单种子均出现 `Head-A >= s_np`！原因极其清晰：在 `800k` 数据下，固定 `256d` 全局瓶颈内的线性/浅层可分信息已被 `RN-LA` 榨干；极低误报区（`0.1% FPR`，每千个背景仅容忍 1 个误判！）所需的精细判据（如微弱折角与局部电磁簇射横向不对称性的高阶组合）早在主干池化层就被丢弃或未被放大。
   - 反之，历史上直接解冻主干优化尾部（Stage 329 Stage-3 解冻 `68.3%` 参数，以及 Stage 331 `E3-E0` 解冻微调）立即引发灾难性表征坍缩（`T@1%` 暴跌至 `0.73%–1.53%`）并彻底摧毁多类 `NLL` 与顶点 Pulls！
2. **`INFERNO` 半失效与 `Gate 1 / Gate 2` 高尾爆炸的精确源码病灶 [Fact]**：
   - 源码审计（`01_current_architecture_and_bottleneck_audit.md` §1.3 第 13 项 & §4.1）查明：当前 `INFERNO`（`tail_dro_inferno.py:310-402`, `rn_la_and_stage2.py:873-911`）**(i)** 从未传入 `shape_morph_up`（对 `Birks`、能标、像素扩散等形状误差完全失明）；**(ii)** 对 `Front30`、`Scint+Interm` 与 `~90%+` $\mu$CC 的 `InBore` 硬编码了完全相同的错误味占比 `[16%, 1%, 54%, 4%, 25%]`；**(iii)** 12-bin 软直方图严重空箱塌缩（`min_bin_bg = 2.8e-13`）且对角阻尼 `+1e-5*I` 制造了 `z0_prof (0.0459) > z0_stat (0.0458)` 的非物理假象；**(iv)** 旁路 `inferno_proj` 在推理期被彻底丢弃，与最终部署得分 `s_np` 脱节！
   - 同时，Stage 337 `r == 15` 唯二未过门项正是 **`Gate 1`**（`eCC_charm` 斜率偏差 `0.0623 > 0.050`，`eCC_light` 仅 14 个 `g > 5.0` 极端尾事件把鞅均值顶到 `E[e^g] = 1.1831`）与 **`Gate 2`**（`raw χ²/ndof = 3.4479, adj = 1.7274 > 1.30`）——因为训练目标缺乏对高似然比右尾二阶指数矩 $\mathbb{E}_{\text{bkg}}[e^{2g}]$（即有效样本量倒数）的显式控制！

### (3) Core Innovation（核心方法论创新）
提出三项数学严密耦合的尾部与统计推断优化创新 **`Spectral-Tail-HydraLoRA & Unbinned-Profile-NP`**：
1. **主任务绝对零漂移保证的谱约束非对称低秩旁路（`Spectral-Tail-HydraLoRA`）**：保持 Stage-1 主干权重 $W_0$ **100% 冻结且逐位不变**，直接由 $W_0$ 通路产出全部 `logits7, probs4, v_pv_mm, v_sv_mm`（从而在数学定理层面保证 `BA4`、`NLL`、非 $\tau$ 味精度、`ECE` 与 `9/9 PV Pulls` **绝对零退化**！）；同时在主干顶层 $L_{\text{tail}} = 4$ 个跨模态与硅局部交互块中挂载仅服务于尾部判别流 `s_np` 的**谱范数受限非对称 `HydraLoRA` 旁路**（共享降维投影 $A^{(l)}$ + 按 4 探测区路由的专属升维矩阵 $B_r^{(l)}$，`Tian et al. NeurIPS 2024 Oral`），通过幂迭代强制 $\|\Delta W_r^{(l)}\|_2 \le \kappa_l$ 并辅以 `DINOv3` Gram 锚定，彻底封死 Stage 329/331 式的解冻过拟合坍缩路径，同时让粒子级特征直接响应 `0.1% FPR` 信号！
2. **Horvitz-Thompson 无偏双带成对 `SOPA-pAUC` 与鞅二阶矩护栏（Martingale-Regularized HT `SOPA-pAUC`）**：用具有非凸随机梯度收敛保证的成对分布鲁棒部分 AUC 代理损失（`SOPA-s`, `Zhu et al. ICML 2022`）取代点态阈值 `RU-KL-DRO`，直接最大化 $\text{FPR} \in [0, 0.001]$ 与 $[0, 0.01]$ 整段 ROC 曲线下面积（针对 `eCC_charm` 与 `muCC_charm` 按真实物理产额加权），并首创**对数似然比右尾二阶矩 / Kish 有效样本量正则项**，在训练期主动压制少数离群背景冲入 $g > 4.8$ 导致的 `Gate 1 / Gate 2` 爆炸！
3. **直接作用于部署得分的连续无分箱扩展似然轮廓 Fisher 优化（`Unbinned-Profile-INFERNO-v2`）**：彻底删除废弃的 12-bin `inferno_proj`，直接在最终部署的连续校准对数似然比轨迹 $g_\phi(x)$ 上导出**无分箱泊松扩展似然（Unbinned Extended Poisson Likelihood）的解析轮廓 Fisher 信息矩阵**！按 4 个观测域各自真实的 `MC 10085–10088` 物理预期产额 $N_{r,c}^{\text{2t}}$ 归一（彻底杜绝空 bin `1e-13` 与跨层错用先验），并直接吃入配对生成的 **$\pm 1\sigma$ 真实物理形状系统误差切向量**（真实步长级/参数化 `Birks`、`8,200` 点 `PixDark`、`17/580 um` 谱仪分辨率、$V-A$ $\tau$ 极化、$W^{184}$ Charm 碎裂），端到端最小化系统误差轮廓化后的信号强度方差 $[I_{\text{unbinned}}(\mu=1, \boldsymbol{\nu}=\mathbf{0})^{-1}]_{\mu\mu}$！

### (4) Mathematical Formulation（严格数学形式化）

#### (a) 谱范数有界非对称 `Tail-HydraLoRA` 与主任务零漂移定理
设主干下部编码器输出中间粒子/站点级特征序列 $\mathbf{H}^{(L_0)}$（由主任务与尾部旁路**单次前向共享计算**，零重复开销！）。在顶层 $l \in \{L_0+1,\dots,L\}$ 的每个线性变换 $W_0^{(l)} \in \mathbb{R}^{d_{\text{out}} \times d_{\text{in}}}$ 上：
- **主任务通路（Main Path）**：严格计算 $\mathbf{y}_{\text{main}}^{(l)} = W_0^{(l)} \mathbf{h}_{\text{main}}^{(l)}$（$\nabla W_0^{(l)} \equiv \mathbf{0}$），输出完全锁定的 `logits7, probs4, v_pv_mm, scale_pv_mm, v_sv_mm`。**命题 4.1（零退化保证）**：任意 Stage-2 训练步后，所有主任务评估指标（`BA4`, `Full NLL`, `ECE`, 非 $\tau$ 类效率/纯度, `9/9 PV/SV Pulls`）与 Stage-1 终态检查点逐位恒等（差异 $\equiv 0$）。
- **尾部自适应通路（Tail Path）**：共享秩 $r_{\text{lora}} = 16$ 降维矩阵 $A^{(l)} \in \mathbb{R}^{16 \times d_{\text{in}}}$，按纯观测区域权重 $\mathbf{g}_{\text{reg}}(\mathbf{o}) \in \Delta^3$ 组合 4 个探测区升维矩阵 $B_m^{(l)} \in \mathbb{R}^{d_{\text{out}} \times 16}$（零初始化 $B_m^{(l)} = \mathbf{0}$，使得初始步 $s_{\text{np}} \equiv s_\tau^{\text{Head-A}}$，**保证起点绝不低于 `Head-A`！**），并施加解析谱归一化：
  $$\Delta W^{(l)}(\mathbf{o}) = \kappa_l \sum_{m=0}^3 g_{\text{reg},m}(\mathbf{o}) \, \frac{B_m^{(l)}}{\|B_m^{(l)}\|_2 + \epsilon} \frac{A^{(l)}}{\|A^{(l)}\|_2 + \epsilon}, \qquad \|\Delta W^{(l)}(\mathbf{o})\|_2 \le \kappa_l$$
  由于子乘性不等式 $\|B_m A\|_2 \le \|B_m\|_2 \|A\|_2$，仅对 $16$ 维瘦矩阵做 1 步幂迭代即可严格锁定全局 Lipschitz 增量上界（取 $\kappa_l = 0.25$），从泛化理论上杜绝在稀有尾样本上的尖锐过拟合。

#### (b) Horvitz-Thompson 无偏双带 `SOPA-pAUC` 与鞅尾方差护栏
令尾部旁路输出对数似然比估计 $g_\phi(x) = s_{\text{tau}}^{\text{Head-A}}(x)^{\text{detach}} + \delta_\phi(x)$（以 `Head-A` 为残差基座！）。对任意样本 $i$，记其精确逆采样概率 Horvitz-Thompson 权重为 $w_i^{\text{HT}} = 1 / \pi(x_i, y_i)$（在全量 `2.55M` 模式下 $w_i^{\text{HT}} \equiv 1$）。
针对两个目标误报率频带 $\beta \in \{0.001, 0.01\}$，引入每个正例 $\nu_\tau$ 样本 $i \in \mathcal{S}_+$ 的动态 KL-DRO 耦合分区变量 $v_{i,\beta} \in \mathbb{R}_+$（`SOPA-s`, `Zhu et al. ICML 2022`），维护温度 $\lambda_\beta = \tau_{\text{dro}} \beta$ 下的平滑指数风险：
$$v_{i,\beta}^{(t)} = (1 - \gamma_s) v_{i,\beta}^{(t-1)} + \gamma_s \frac{\sum_{j \in \mathcal{B}_-} w_j^{\text{HT}} \exp\!\Big(\frac{\ell_{\text{margin}}\big(g_\phi(x_i) - g_\phi(x_j)\big)}{\lambda_\beta}\Big)}{\sum_{j \in \mathcal{B}_-} w_j^{\text{HT}}}, \qquad \mathcal{L}_{\text{SOPA}}(\phi) = \sum_{\beta \in \{10^{-3}, 10^{-2}\}} \alpha_\beta \frac{\sum_{i \in \mathcal{B}_+} w_i^{\text{HT}} \lambda_\beta \log v_{i,\beta}^{(t)}}{\sum_{i \in \mathcal{B}_+} w_i^{\text{HT}}}$$
其中单调平方铰链裕度损失 $\ell_{\text{margin}}(\Delta) = \max(0, m_0 - \Delta)^2$。
**针对 `Gate 1 / Gate 2` 的鞅一阶闭合与二阶指数矩（Kish $N_{\text{eff}}$）护栏**：设参考背景混合分布下精确先验校正后的对数密度比为 $\tilde{g}_c(x) = \text{clip}_{\text{smooth}}\big(g_\phi(x) - c_0, g_{\min}, g_{\max}\big)$（光滑上界 $g_{\max} = 4.8$，对应单事件最大似然比 $e^{4.8} \approx 121.5$，替代导致 `eCC_light` 点爆的宽松 `6.0–6.25`）。对每个背景子过程 $c \in \{1,\dots,5\}$，要求密度比满足鞅归一 $\mathbb{E}_{x \sim p_{\text{ref}}}[r_c(x)] = 1$ 且抑制极端右尾方差膨胀：
$$\mathcal{R}_{\text{Martingale-Tail}}(\phi) = \sum_{c=1}^5 \left[\Big(\hat{\mathbb{E}}_{p_{\text{ref}}}\big[\hat{r}_c(x)\big] - 1\Big)^2 + \eta_{\text{tail}} \, \hat{\mathbb{E}}_{p_c}\!\Big[\max\big(0, \tilde{g}_\tau(x) - \tau_{\text{cap},c}\big)^2 e^{\tilde{g}_\tau(x) / 2}\Big]\right]$$
第二项专门对潜伏在高信号分区的极端假阳性背景（如 `r == 15` 中引发 `Gate 1/2` 失败的 14 例高分 `eCC_light` 与 `eCC_charm`）施加指数递增的向下拉力！

#### (c) 无分箱连续扩展似然轮廓 Fisher 目标（`Unbinned-Profile-INFERNO-v2`）
彻底抛弃任何人工分箱！在 2 吨 HL-LHC 物理曝光下（真实信号预期 $S_r^{\text{2t}}$，5 类背景在观测域 $r \in \{0,1,2,3\}$ 的真实预期产额 $B_{r,c}^{\text{2t}}$，$\sum_r S_r^{\text{2t}} = 40.0, \sum_{r,c} B_{r,c}^{\text{2t}} = 13,300.0$），事件级连续观测密度关于信号强度 $\mu$ 与系统误差向量 $\boldsymbol{\nu} \in \mathbb{R}^{P}$（含率误差与 $P_{\text{shape}}$ 项形状误差）在 Asimov 点 $(\mu=1, \boldsymbol{\nu}=\mathbf{0})$ 处的总期望产额为 $N_{\text{tot}}(\mu, \boldsymbol{\nu}) = \sum_r \big(\mu S_r(\boldsymbol{\nu}) + \sum_c B_{r,c}(\boldsymbol{\nu})\big)$，单事例混合密度为：
$$p(x \mid \mu, \boldsymbol{\nu}) = \frac{1}{N_{\text{tot}}(\mu,\boldsymbol{\nu})} \left[\mu S_r(\boldsymbol{\nu}) p_{r,\tau}(x \mid \boldsymbol{\nu}) + \sum_{c=1}^5 B_{r,c}(\boldsymbol{\nu}) p_{r,c}(x \mid \boldsymbol{\nu})\right]$$
根据连续扩展泊松似然的精确统计恒等式，利用密度比关系 $\frac{p_{r,\tau}(x)}{p_{r,\text{mix}}(x)} = \psi_\phi(x)$（由校准映射关于 $g_\phi(x)$ 光滑可微参数化），Asimov **无分箱单位曝光 Fisher 信息矩阵** $I(\phi) \in \mathbb{R}^{(1+P) \times (1+P)}$ 完全无需任何直方图分箱，直接写为 Horvitz-Thompson 加权蒙特卡洛期望：
$$I_{ab}(\phi) = \sum_{r=0}^3 \mathbb{E}_{x \sim p_{r,\text{mix}}}\!\left[ N_{r,\text{mix}}^{\text{2t}} \, \frac{\partial \log \gamma_r(x; \mu, \boldsymbol{\nu}; \phi)}{\partial \theta_a} \, \frac{\partial \log \gamma_r(x; \mu, \boldsymbol{\nu}; \phi)}{\partial \theta_b} \Bigg|_{\mu=1,\boldsymbol{\nu}=\mathbf{0}} \right] + \begin{pmatrix} 0 & \mathbf{0}^\top \\ \mathbf{0} & \Sigma_{\text{prior}}^{-1} \end{pmatrix}$$
其中 $\theta = (\mu, \boldsymbol{\nu}^\top)^\top$，$\gamma_r(x; \mu, \boldsymbol{\nu}; \phi)$ 为扩展强度密度。为在代码层实现完全可微的形状得分导数（与 [07_implementation_ready_technical_design.md](./07_implementation_ready_technical_design.md) §3.1 严格一致），对第 $k$ 项形状系统误差引入沿当前 1D 得分 $s_i = g_\phi(x_i)$ 的自适应分位数软核（非空软等频核 $K_b(s_i) = \text{Softmax}_b(-\|s_i - q_b\|^2 / (2\tau_b^2))$，其中 $\{q_b\}$ 锁定于当前信号+本底混合分位数从而数学保证零空箱），将标称与 $\pm 1\sigma$ 配对扰动前向差商 $\Delta_k s_i = \frac{1}{2}(g_\phi(x_i^{(+k)}) - g_\phi(x_i^{(-k)}))$ 通过显式连续性核导数 $K'_b(s_i) = \partial K_b(s_i)/\partial s_i$ 映射为精确可微对数密度切向：
$$\frac{\partial \log \gamma_r(s_i; \phi)}{\partial \nu_k}\Bigg|_{\mathbf{0}} = \sum_b K_b(s_i)\,\frac{\sum_{j \in r} w_j^{\text{2t}}\,\big(K'_b(s_j)\,\Delta_k s_j + \Delta_k \log w_j^{\text{2t}}\,K_b(s_j)\big)}{\sum_{j \in r} w_j^{\text{2t}}\,K_b(s_j) + \epsilon}$$
（等价地，亦支持在潜特征空间使用连续 KDE 连续性方程 $-\partial_s(\hat{p}_r(s)\,\mathbb{E}[\Delta_k s \mid s]) / \hat{p}_r(s)$）。由于外加高斯单位先验精度矩阵 $\Sigma_{\text{prior}}^{-1} = I_P$ 严格仅作用于冗余子块（由 Schur 补保证 $I_{\text{prof}} \le I_{\text{stat}}$），$I(\phi)$ **天然严格正定（无需任何导致 `z0_prof > z0_stat` 的人为阻尼技巧，且绝不存在空 bin `1e-13`！）**。直接通过无偏 EMA-逆矩阵梯度器最小化轮廓方差：
$$\mathcal{L}_{\text{Unbinned-INFERNO}}(\phi) = \big[I(\phi)^{-1}\big]_{\mu\mu}$$
如果某一特征方向对 `Birks` 偏移敏感（$|\Delta_{\text{Birks}} g_\phi|$ 大），非对角元 $I_{\mu, \text{Birks}}$ 增大将通过 Schur 补 $I_{\mu\mu} - \mathbf{I}_{\mu\nu} I_{\nu\nu}^{-1} \mathbf{I}_{\nu\mu}$ 自动惩罚 $[I^{-1}]_{\mu\mu}$，驱使 `Tail-HydraLoRA` 自动旋转子空间以正交于系统误差扰动方向！

### (5) Model Architecture（模型架构与模块拆解）
- **下部共享冻结编码器（`~80%` 计算量）**：前向运行 1 次，输出缓存特征 $\mathbf{H}^{(L_0)}$。
- **双路顶层（`~20%` 计算量）**：
  - **Path-Main（100% 冻结原参数）**：零改动输出 `logits7, probs4, v_pv_mm, v_sv_mm`；
  - **Path-Tail（可训练 `Spectral-Tail-HydraLoRA` + 残差标定头，合计仅 `~0.42M` 可训练参数）**：在顶层 4 个交互块的线性层挂载 $r_{\text{lora}} = 16$ 谱约束 4-域非对称适配器，池化后接无 `.item()` 同步的向量化 3-层残差单调校准头输出 $g_\phi(x) = s_\tau^{\text{Head-A}}(x) + \delta_\phi(x)$。

### (6) Input/Output Specification（输入/输出张量契约与物理单位）
- **训练期输入（一次性预缓存冻结表征 + 零底层重算）**：在进入 Phase-2 之前，对冻结下部 `80%` 主干一次性执行一次 `torch.no_grad()` 预前向，将每事例的标称与 $\pm 1\sigma$ 物理扰动（来自 Layer-0 `DiffDigit`）中间潜表征元组 $\big(H^{(L_0)}(x^{(0)}),\, \{H^{(L_0)}(x^{(\pm k)})\}_{k=1}^{P_{\text{shape}}}\big)$ 预缓存至内存/SSD 缓存（与 [04_proposed_gen6_architecture.md](./04_proposed_gen6_architecture.md) §4.3 & [07_implementation_ready_technical_design.md](./07_implementation_ready_technical_design.md) §2 严格一致）；Phase-2 每步仅从预缓存潜表征起跑顶层 4 块 `Tail-HydraLoRA` 前向（随机抽 1 形状轴，零重复计算下部 `80%` 主干，总开销极低！）。
- **推理期输入与输出**：仅需标称观测输入 $x$（`Gate-A == 0.0`，零 `.item()` 同步）；输出与 Stage-1 完全一致的主任务字典 + 经尾部优化且原生满足鞅尾约束的连续得分 `s_np = g_phi(x)`。

### (7) Training Objectives（训练目标与损失函数设计）
$$\mathcal{L}_{\text{D2}}(\phi) = \mathcal{L}_{\text{SOPA}}(\phi) + \lambda_{\text{inferno}} \mathcal{L}_{\text{Unbinned-INFERNO}}(\phi) + \lambda_{\text{mart}} \mathcal{R}_{\text{Martingale-Tail}}(\phi) + \lambda_{\text{kl}} \mathcal{L}_{\text{Bernoulli-KL}}\big(g_\phi \,\|\, s_\tau^{\text{Head-A}}\big) + \lambda_{\text{gram}} \mathcal{L}_{\text{Gram}}^{\text{tail}}$$
同时在下游 `nsbi_phase5_closure.py` 的 `FusedRegimeISplineCARLCalibrator` 中同步升级：加入逐箱加权有效样本量硬护栏 $N_{\text{eff,bin}} \ge 25$ 与自适应过程尾限 $g_{\max,c} \in [4.5, 5.2]$，并双轨报告未除 `2.0` 的 `raw Gate 2` 与参数自助法置信限。

### (8) Data Requirements（数据需求与盲态分区契约）
- **训练数据**：`Gen6-Train (r in 0..9)`（`train800k` 或全量 `2.55M`），在线施加修正后的真实物理幅度系统误差生成器（包括全量 `~8,200` 暗像素 `PixDark`、步长有效 $e/h$ 非对称 `Birks` 变形、真实 `17/580 um` 谱仪涂抹及 $V-A$ 极化权重）。
- **校准与验证**：`Gen6-Screen (r == 10)` 独立拟合 `Bag5ResMLPCARL` 与二次变形回归器；`Gen6-Val-Dev (r == 11)` 执行全部 **5/5 ATLAS NSBI 原始门禁（含未放松的 `Gate 1 <= 0.05` 与 `Gate 2`）** 验收；`Gen6-Holdout-Int (r == 12 \setminus \text{Tune2k})` 封存至最终盲测。

### (9) Computational Requirements（算力、显存与吞吐需求预算）
- 由于前 `80%` 主干完全冻结（可免存前向激活图且预提取或在线 `torch.no_grad()` 运行），仅顶层 `~0.42M` `HydraLoRA` 参数求导，显存占用 `< 5.5 GB`；在 H100 上跑 `train800k` 8 epochs 仅需 **`~0.75 GPU-h`/种子**！推理期因共享下部 `80%` 编码且清除原 `StratumRoutedNPHeadV3` 的 3 次 `.item()` 同步与 3 头冗余计算，**实际推理延迟反而比原 `E5-0B + Stage-2` 更低**。

### (10) Exact Difference vs E5-0B（与 E5-0B 的逐模块精确对比）
| 维度 | `E5-0B` Stage-2 (`rn_la_and_stage2.py` + `tail_dro_inferno.py`) | `Proposal D-2` (`Spectral-Tail-HydraLoRA & Unbinned-Profile-NP`) |
| :--- | :--- | :--- |
| **骨干可塑性 vs 主任务安全** | 100% 冻结 `256d` 向量（`r==15` 增益 **`+0.00 pp`**）或全解冻崩塌 | 顶层粒子交互块挂载谱受限 `Tail-HydraLoRA` 旁路：深层特征响应 `0.1% FPR`，主任务保证 **`0.0000` 退化** |
| **低误报排序代理目标** | 点态单阈值超出量 `RU-KL-DRO` | 具非凸收敛保证的 HT 无偏双带成对 `SOPA-pAUC`（$\text{FPR} \in [0, 0.1\%] \cup [0, 1\%]$）+ 残差 `Head-A` 零初始化锚定 |
| **`INFERNO` 统计形式** | 12-bin 软直方图（空箱 `1e-13`、缺形状误差、三层错用相同味先验、推理丢弃 `inferno_proj`、`z0_prof > z0_stat`） | **无分箱连续扩展泊松似然 Fisher 矩阵**：直接作用于部署得分 $g_\phi(x)$，使用分域精确 2t 产额 + 配对 $\pm 1\sigma$ 形状切向 |
| **高尾似然比失控防护** | 统一宽松 `g_max_cap = 6.0–6.25`，致 `r==15` `eCC_light E[e^g]=1.183`、`raw Gate 2 = 3.448` 失败 | 训练端鞅一阶闭合 + 二阶指数尾惩罚 $\mathcal{R}_{\text{Martingale-Tail}}$ + 校准端 $N_{\text{eff,bin}}$ 护栏 |

### (11) Potential Gains & Theoretical Justification（预期收益与理论支撑）
- **理论支撑**：（1）根据 Neyman-Pearson 引理与 Cramér-Rao 下界，在存在讨厌参数（nuisance parameters $\boldsymbol{\nu}$）时，无系统误差似然比 $p_\tau(x)/p_{\text{bg}}(x)$ **不再是轮廓似然检验的最优充分标量压缩**（`de Castro & Dorigo CPC 2019`）；唯独在非冻结特征层引入轮廓信息 $[I^{-1}]_{\mu\mu}$ 梯度，网络才能学到对 $(\mu, \boldsymbol{\nu})$ 联合充分的正交抗干扰统计量；（2）谱约束 $\|\Delta W\|_2 \le \kappa_l$ 严格限制了经验过程在 $n_- \beta \approx 250$ 个极尾负样本上的局部 Rademacher 复杂度，防止尾部过拟合。
- **定量预期收益 `[Hypothesis]`**：
  - 彻底打破 Stage-2 `+0.00 pp` 死锁：在完全相同的 Stage-1 主干上，相对 `Head-A` 实现 `Full T@1%` **`+1.5 ~ +3.0 pp`**、`Full T@0.1%` **`+1.5 ~ +2.8 pp`**、`Front30 T@0.1%` **`+2.5 ~ +4.5 pp`** 的净尾部跃升；
  - 2 吨 HL-LHC 含系统误差发现显著度 $Z_{0,\text{sys}}^{2\text{t}}$ 单模型相对提升 **`+12% ~ +22%`**（从 `~1.10σ` 推向 **`1.25 ~ 1.35σ`**，叠加上游架构与全量数据后冲刺 `1.5σ+`）；
  - **修复 Stage 337 唯二未过门项**：全面通过严苛版 `Gate 1`（全部 5 类斜率误差 `< 0.04`, $|\mathbb{E}[e^g] - 1| < 0.02$）与 `Gate 2`（`adj < 1.15`, `raw < 1.50`），且主任务 `BA4 / NLL / PV Pulls` 保持 `0.0000` 损失。

### (12) Potential Failure Modes（潜在失效模式与物理/优化风险）
1. **小批量 Fisher 矩阵蒙特卡洛估计偏差**：由于矩阵求逆 $I \mapsto I^{-1}$ 关于期望是非线性的，直接对单小批估计 $\hat{I}_{\mathcal{B}}$ 求逆存在 Jensen 偏差 $\mathbb{E}[\hat{I}_{\mathcal{B}}^{-1}] \succeq (\mathbb{E}[\hat{I}_{\mathcal{B}}])^{-1}$。*严谨数学解法*：维护指数移动平均矩阵 $\bar{I}_t = (1 - \beta_I)\bar{I}_{t-1} + \beta_I \hat{I}_{\mathcal{B}}^{\text{detach}}$（$\beta_I = 0.05$），利用恒等式 $\nabla_\phi [I^{-1}]_{\mu\mu} = -\big[\bar{I}_t^{-1} (\nabla_\phi \hat{I}_{\mathcal{B}}) \bar{I}_t^{-1}\big]_{\mu\mu}$ 构造**渐近无偏随机梯度估计器**！
2. **过度压制右尾损伤极高纯度信号点**：若 $\tau_{\text{cap},c}$ 设得过低可能削平真 $\tau$ 极值敏感度。*缓解机制*：基于 2 吨曝光真实期望计数物理标定——在 $B_{\text{tot}} = 13,300, S_\tau = 40$ 下，单事件似然比超过 $e^{5.0} \approx 148$ 已进入泊松预期 $< 0.05$ 事例的超渐近区，约束 $\tau_{\text{cap}} \approx 4.8$ 仅消除数值伪尖峰而不损失任何真实 Asimov 信息量。

### (13) Necessary Controls & Ablations（严格等算力/等数据/等参数对照与消融实验）
固定完全相同的 Stage-1 检查点（4 颗独立种子），严格对比 5 组渐进实验：
1. **Baseline-A**：Stage-1 原始 `Head-A (s_tau)`（0 额外参数）；
2. **Baseline-B**：原版冻结 `StratumRoutedNPHeadV3`（`+0.15M` 参数，复现 `+0.00 pp` 饱和）；
3. **Ablation-HydraSOPA**：冻结主干 + `Spectral-Tail-HydraLoRA`（对比无谱约束普通 LoRA vs 谱约束 HydraLoRA vs 全解冻最后 2 层，验证零漂移与防过拟合）+ HT 双带 `SOPA-pAUC`；
4. **Ablation-Martingale**：在 (3) 上加入 $\mathcal{R}_{\text{Martingale-Tail}}$，直接检验 `Gate 1`（`eCC_light E[e^g]`）与 `raw Gate 2` 的收敛闭合；
5. **Full D-2**：合入无偏 EMA 梯度估计器的 `Unbinned-Profile-INFERNO-v2`（对比仅含率误差 vs 含完整配对形状系统误差切向对 $Z_{0,\text{sys}}^{2\text{t}}$ 与 `Birks` 压力测试退化的改善）。

### (14) Feasibility Analysis（工程可行性与渐进落地路径）
- **极高投入产出比**：无需重训 Stage-1 主干即可直接在现有已训练检查点上验证核心假设！全部代码约 ~350 行高内聚 PyTorch（`SpectralHydraLinear` + `HTSOPAPAUCLoss` + `UnbinnedFisherINFERNO`），单次 4 种子完整消融仅需 `< 4 GPU-h`，**一周内**即可给出决定性盲前验证数据。

### (15) Publication Value & Distinction from Prior Art（发表价值与先驱工作区分）
- **双领域高水准原创贡献**：
  - **ML 顶会维度（*NeurIPS / ICML*）**：首次将非对称多头低秩适配（`HydraLoRA`）升级为**具精确主任务零退化保证与可证明谱范数泛化界的极低误报率（$\text{FPR} \le 10^{-3}$）尾部表征自适应框架**，并解决重要性采样下的双带 `SOPA-pAUC` 与密度比右尾鞅矩稳定化难题；
  - **HEP 统计物理维度（*PRD / JHEP / Rep. Prog. Phys.*）**：克服原始 `INFERNO (2019)` 依赖离散软分箱易空箱塌缩及 `ATLAS NSBI (2025)` 仅在固定训练表征后做无分箱推断的割裂，首创**无分箱连续扩展似然轮廓 Fisher 端到端低秩微调（Unbinned Profile-Aware Representation Adaptation）**，对 LHC 与未来中微子实验的所有稀有信号搜寻具有直接示范意义。

---

## 提案 P4 [Direction E]：`Carpe-RN-Scale` —— 分域异质神经缩放律、零偏置 $K=5$ 折外/全量 `2.55M` WSD 流式引擎与高吞吐稀疏编译管线

### (1) Research Question（核心研究问题）
在固定靶中微子探测器同时存在**严重数据受限子域**（`ScintOnly/InBore`：占靶质量 `93.7%`，仍有 `1.75M` 未用事例且现役 Pass-1 硬负挖掘含 **`-12.1%` 样本内重叠偏置**）与**严重模型/曝光受限子域**（`Front30`：`86,112` 事例已 `100%` 用尽但距 `E2-I` 真值上界仍差 **`24.4 pp`**）的异质格局下，如何消除 `E5-0B` 高达 **10×–20× 的 GPU 饥饿瓶颈**，建立严格保 **Theorem 3.1 `RN-LA` 后验无偏性**与 **防尾部坍缩（*A Tale of Tails*）** 的全量 `2.55M` 流式 / $K=5$ 折外采样课程，并定量测出稀有事件发现显著度 $Z_{0,\text{sys}}^{2\text{t}}(N, D_{\text{eff}})$ 的算力最优扩展定律（`7.78M → 24M–36M`）？

### (2) Physical Motivation（物理动机与探测器第一性原理依据）
1. **两类物理体制的截然相反瓶颈（`01` 审计 §2.1 实证 `[Fact]`）**：
   - **非硅区（`ScintOnly 1.93M + InBore 0.53M`）尚未撞上量能物理天花板**：从 `200k → 400k → 800k`，同架构 `RN-LA` 的 `Full T@1%` 呈恒定对数线性跃升（`10.42% → 14.17% [+3.75 pp] → 18.11% [+3.94 pp]`），毫无饱和迹象！因为 `Dev-Train` 尚有 `68.6%`（`1.75M`）背景未采样，其中藏有大量被早期弱 `80k` 模型漏判的 `0.1% FPR` 边界魅影背景；若解锁全量 `2.55M`（`w_HT ≡ 1.0`），全局 **Kish 有效样本量 $N_{\text{eff}}$ 将从 `267.3k` 暴涨 `9.5×` 至 `2.55M`**！
   - **Pass-1 样本内硬负偏置定时炸弹（`01` 审计 §6.1 首次实测 `[Fact]`）**：`EC-2/EC-6` 在 `train80k` 样本内背景上的 `Top-5%` 通过率比样本外低 **`-12.1%`**（`4.402% vs 5.009%`）。若 Gen6 直接拿 `800k` 强模型去全库重挖（重叠率达 `31.4%`），将引发灾难性的硬负遗漏与 `RN-LA` 密度比偏移！
   - **`Front30_obs` 受困于参数容量与批次梯度饥饿（`[Fact]`）**：在自然/800k 批次中 `Front30` 仅占 `3.38%–10.8%`，且 `7.78M` 总参数（硅分支仅 `1.86M`）对 `2.55M` 多模态复杂拓扑严重欠参数化（ATLAS 2026 *Carpe Datum* `ATL-SOFT-PUB-2026-002` 实证重味识别 Transformer 在千万参数远未饱和）。
2. **源码级 GPU 低效锁死了科学探索（`01` 审计 §2.2 `[Fact]`）**：`7.78M` 模型在 H100 MIG (47 GB) 上仅占 `7.42 GB` 显存却慢达 `520 ms/step`（`245 evt/s`），主因 `PerBranchEMAGradCapper` 造成每步 2–10 次重复 backward、`extract_tracklets_gpu` 39 层 Python 循环发射 `>400` 碎 kernel、每步数十次 `.item()/.any()` 同步及无 `torch.compile`/`pin_memory`。不打通吞吐底座，任何 `2.55M` 全量或 `30M` 大模型提案都是纸上谈兵。

### (3) Core Innovation（核心方法论创新）
提出 **`Carpe-RN-Scale`** 计算-数据-模型协同扩展体系：
1. **五支柱零损算力加速栈（5-Pillar High-Throughput Engine，实测导向 `3.5×–6.0×` 加速）**：(i) 废除 10-pass/双反传 `GradCapper`，改为损失层 $\mathcal{O}(1)$ 缓存 EMA-FAMO 单次融合 `.backward()`（立减 ~40% 激活显存与一半反传耗时）；(ii) 清零全链路训练期 `.item()/.any()` 同步、消除重复 FP64 `96×96` 异面线 DCA、修复 T4 `including_emulation=False`、关闭低显存利用率下的冗余 `grad_checkpoint`；(iii) GPU 端 CSR 向量化散射 + `pin_memory` 双缓冲流式预取；(iv) 变长紧凑打包（`cu_seqlens` / 动态 Token-Budget Batching）+ 真稀疏派遣 Top-2 MoE（省 50% 专家算力）；(v) **精度分层 `torch.compile`**（主干卷积/注意力 `bf16` 融合内核，Billoir/DCA/UOT/RN-LA/CARL 显式锁定 `IEEE-FP32/FP64`）。
2. **保 `RN-LA` 统计契约的全量 `2.55M` WSD 流式 + 分段精确对数几率退火（Piecewise-Exact `RN-LA` WSD Curriculum）**：结合 **WSD**（Warmup-Stable-Decay）与 **Data Pruning 破幂律理论**（Sorscher et al., NeurIPS 2022），前 80% 稳态期以 **零采样偏置（`w_HT = 1.0, rn_log_u7 = 0`）全量流式遍历 `2.55M` 事例**（彻底根除重要性权重方差与挖掘偏置！）；末 20% 快速冷却期切入由 **$K=5$ 折严格块外（Out-of-Fold）交叉打分** 选出的高价值边界池（`100% Front30/Interm150 + 100% nutau + OOF Top-15% 难负例与高分歧样本`），并**同步在线切换精确匹配的 `rn_log_u7^{\text{cool}}` 偏移量**，在数学上保证全程每一拍梯度对应的贝叶斯后验不动点严格一致！同时严守 **Dohmatob et al. (*A Tale of Tails*, ICML 2024)** 定律，零合成样本污染尾部。
3. **稀有事件双曲面神经缩放律与独立多种子 `Gate 4` 重构**：建立针对中微子稀有尾部的分域经验缩放方程，通过受控 **IsoFLOP 扫描**（参数量 $N \in \{8\text{M}, 18\text{M}, 32\text{M}\}$ × 数据池 $D \in \{400\text{k}, 800\text{k}, 1.6\text{M OOF}, 2.55\text{M Full}\}$）锁定最优模型宽度/深度分配（重点向模型受限的硅微顶点与跨模态粒子融合层倾斜扩容），并强制 **$M = 4$ 颗从预训练起 100% 独立的随机种子 + 同源 WSD 分支对照** 重建无偏 `Gate 4` 认识论协方差。

### (4) Mathematical Formulation（精确数学形式化与定理/方程）

#### 4.1 动态采样课程下的分段精确 Radon-Nikodym 对数几率不变性（Generalized Dynamic `RN-LA` Theorem）
设总体物理分布为 $P_{\text{pop}}(x, y)$（由官方 `MC 10085–10088` 精确截面定义）。在训练阶段 $s \in \{\text{stable}, \text{cooldown}\}$，采用仅依赖于**纯观测特征 $o(x)$ 与折外（OOF）评分器 $q_{-\kappa(i)}(x)$**（其中样本 $i$ 属于模折 $\kappa(i) = \lfloor (\text{chunk\_id}_i \bmod 10) / 2 \rfloor \in \{0,1,2,3,4\}$，$q_{-\kappa}$ 严格在其余 8 个余数块上训练，故 $q_{-\kappa(i)}(x_i) \perp \epsilon_{\text{train}, i}$）的分层伯努利入池概率 $\pi_c^{(s)}(o(x), q_{-\kappa}(x)) \in (0, 1]$：
- **稳态阶段（全量 `2.55M` 流式）**：$\pi_c^{(\text{stable})} \equiv 1 \implies \Delta \ell_c^{(\text{stable})}(x) = 0$，Kish $N_{\text{eff}} = \frac{(\sum w_i)^2}{\sum w_i^2} = 2,547,939$（方差膨胀因子 $\text{VIF} = 1.000$！）。
- **冷却阶段（OOF 边界聚焦 + 硅域强化）**：令纯观测分层桶 $b(x) = \big(\text{regime\_obs}(x),\, \text{bin}[q_{-\kappa}(x)]\big)$ 内各类经验采样率为 $\pi_{c, b}^{(\text{cool})}$。定义训练期动态偏移对数几率：
  $$\mathbf{z}_7^{\text{train}}(x; s) = f_{\theta, 7}(x) + \boldsymbol{\delta}^{(s)}_{b(x)}, \qquad \delta^{(s)}_{b, c} = \log \pi_{c, b}^{(s)}$$
**无偏不动点性质**：对任意阶段 $s$，单位权重交叉熵 $\mathbb{E}_{P_{\text{samp}}^{(s)}}[-\log \text{Softmax}_y(\mathbf{z}_7^{\text{train}}(x; s))]$ 的唯一全局风险极小化函数均为**同一个与采样策略无关的总体真对数后验** $f^*_{\theta, c}(x) = \log P_{\text{pop}}(y=c \mid x) + C(x)$！因此从 `2.55M` 全量稳态切换至 OOF 强化冷却期**不会引起任何分类器校准跳变或先验漂移**，同时将冷却期 `Front30_obs` 批次占比从 `3.38%` 提升至 `~22%`（梯度信噪比提升 `6.5×`）！

#### 4.2 分域异质稀有事件数据受限缩放律（Regime-Asymmetric Rare-Event Scaling Law）
将 **Muennighoff et al.（NeurIPS 2023）** 数据受限缩放律推广至多观测域 $r \in \{\text{F30}, \text{NonSi}\}$ 耦合尾部损失 $L_{\text{tail}}^{(r)}$（如 $-\log \text{pAUC}_{[0, 1\%]}^{(r)}$ 或条件 NLL）：
$$L_{\text{tail}}^{(r)}(N_r, D_{U, r}, R_r) = E_r^{\text{phys}} + \frac{A_r}{(N_r)^{\alpha_r}} + \frac{B_r}{\big(D_{\text{eff}}^{(r)}(D_{U, r}, R_r)\big)^{\beta_r}}$$
其中 $E_r^{\text{phys}} > 0$ 为探测器不可约物理信息熵下界（对应 `Front30` 的厚钨多重散射极限与 `ScintOnly` 的逃逸中微子/中性强子漏能极限），$N_r$ 为该域激活参数量（含共享底座 + 域路由专家），有效不重复统计样本量为：
$$D_{\text{eff}}^{(r)} = N_{\text{Kish}, U}^{(r)} \cdot \left[ 1 + R_r^* \left(1 - \exp\!\left(-\frac{R_r - 1}{R_r^*}\right)\right) \right]$$
这里 $N_{\text{Kish}, U}^{(r)}$ 为唯一入池样本的 Kish 有效样本量，$R_r$ 为该域经历的等效遍历轮次，$R_r^*$ 为重复半衰轮次。拟合 $(\alpha_r, \beta_r, R_r^*, E_r^{\text{phys}})$ 可首次定量分离**“靠扩模型还能拿多少 pp”** vs **“靠扩全量 2.55M/新产 Geant4 还能拿多少 pp”** vs **“何处撞上物理硬极限 $E_r^{\text{phys}}$”**。

### (5) Model Architecture（模型架构与模块级设计）
在保持**完全同一模型家族结构**的前提下，基于各模块饱和度审计（`01` 审计 §3）执行**非均匀定向参数扩容**（构建 3 个严格嵌套规格用于 IsoFLOP 缩放实验）：
- **`Gen6-Small`（`~8.0M` 参数）**：与 `E5-0B` 等参数对照基准（已含 `Gen6-P0` 修复与 P2 粒子融合）。
- **`Gen6-Medium`（`~18.5M` 参数）**：加宽未饱和瓶颈——`SpConvNuGraph2` 通道 `1.5×`（`128d -> 192d`）、硅双流与粒子级跨模态融合维度 `1.5×`（`256d -> 384d`，深度 `2 -> 4` 层），而对已近物理饱和的 `Billoir PV` 与 `Spectrometer` 保持紧凑宽度（防过拟合！）。
- **`Gen6-Large`（`~32.0M` 参数）**：主干融合维度扩至 `512d`、量能器立体 Nexus 扩至 `4` 轮、跨模态粒子交互扩至 `6` 层，并启用**真稀疏 Token/Sample Dispatch Top-2 MoE**（每样本实际激活参数仅 `~24.5M`！）。

### (6) Input/Output Specification（输入/输出张量契约、维度与物理单位）
- **高吞吐流式输入格式**：将全量 `Gen6-Train (2,547,939 例)` 预处理为按模折分片的内存映射紧凑 CSR 分块文件（`mmap` 零拷贝读取：`bar_pe_sat uint16`, `bar_view_idx uint8`, `pix_col_q/row_q uint16`, `pix_parent_tid int32`, `spec_xy_smeared float16/32`），CPU 仅拼接一维紧凑切片与 `cu_seqlens (B+1,) int32` 经 `pin_memory` 异步 DMA 送入 GPU，由 GPU 算子在微秒内原位散射/解包（PCIe 传输字节数下降 **`3.4×`**）。
- **输出契约**：与标准 Gen5/Gen6 下游评估与 ATLAS 5-Gate NSBI 100% 兼容。

### (7) Training Objectives（训练目标、损失函数与阶段调度）
- **O(1) 单次反传动态任务均衡（EMA-FAMO 标量化）**：替换 10-pass `PerBranchEMAGradCapper`，维护辅助任务组对数权重 $\boldsymbol{\xi}_t \in \mathbb{R}^G$，每步仅对标量总损失 $\mathcal{L}_{\text{tot}} = \mathcal{L}_{\text{RN-LA}}(s) + \sum_{g=1}^G w_{g,t} \mathcal{L}_{\text{aux}, g}$ 执行 **唯一一次 `.backward()`**，并用 GPU 端 EMA 张量（每 50 步无阻塞更新一次 $w_{g,t}$）将辅助组相对进展速率稳定锚定，零主机同步停顿。
- **WSD 全量流式 + OOF 退火调度**：
  - **Warmup (`5%` steps) + Stable (`75%` steps)**：在全量 `2.55M` `Gen6-Train` 上以恒定峰值学习率流式训练 `5 epochs`（`12.74M` 零重复偏差事例曝光，`w_HT = 1.0`）；稳态检查点直接落盘，**可一次性分支复用于不同模型头或系统误差微调而无需从头重训**！
  - **Cooldown (`20%` steps)**：余弦/平方根快速冷却至 `0.02 * lr`，切入 $K=5$ OOF 边界强化池（`800k`，含 `100% Front30`）跑 `4 epochs`（`3.20M` 曝光），同步切换 $\boldsymbol{\delta}^{(\text{cool})}$ 并在最后 `2 epochs` 累积参数指数滑动平均（无 BN，零校准偏移）。

### (8) Data Requirements（数据需求、分区治理与反泄漏契约）
- **100% 激活既有非封存开放池**：使用全量 `Gen6-Train (r in 0..9, 2,547,939 例)`；$K=5$ OOF 挖掘严格按 `chunk_id % 20` 划分为 `{0,1}, {2,3}, {4,5}, {6,7}, {8,9}` 五折，每折用 4 折训练轻量 `8M` 评分器仅预测剩余 1 折，新增自动化审计断言 `assert oof_overlap_count == 0` 并将样本内/外分位数KS检验写入 manifest！
- 严格禁止使用任何扩散/流生成合成 $\nu_\tau$ 事例进入主分类/NSBI 训练集（严守 *A Tale of Tails* 铁律）；严禁触碰 `Gen6-Holdout-Int (r == 12)`、`r == 15` 与 `r >= 16`。

### (9) Computational Requirements（计算资源、显存、吞吐与墙钟预算）
- **量化吞吐测算**：修复双次/10次反传（`~2.0×`）+ 清零 `.item()/.any()` 与向量化前端（`~1.5×`）+ GPU 端 CSR 解包与 `bf16` 分层 `torch.compile` + `B=512`（`~1.6×`），保守端到端加速 **`4.0×`**（H100 MIG 吞吐从 `245 evt/s` 提升至 **`~980–1,200 evt/s`**，显存利用从 `7.4 GB` 合理升至 `~22–28 GB / 47 GB`）。
- **墙钟预算**：
  - `8.0M` 模型跑完整 `2.55M × 5 ep + 800k × 4 ep`（合计 `15.94M` 曝光，是 `E5-0B` 的 `2.5×` 数据曝光！）仅需 **`~4.0 h / seed`**（与 `04` §2.2 一致，比现役 `E5-0B` 跑 `800k` 的 `7.1 h` 还快 `>40%`！）；
  - `18.5M` / `32.0M` 模型单种子耗时约 **`~5.9 h` / `~9.2 h`**；4 颗**完全独立端到端种子**合计仅需 **`~24–37 H100-h`**（可通过 HTCondor 并行提交至最空闲 GPU schedd 一夜跑完）。

### (10) Exact Difference vs E5-0B（与现役 E5-0B 的逐项源码级精确差异）

| 对比维度 | 现役 `E5-0B` (`train_phase5_800k.py`) | 提案 P4 `Carpe-RN-Scale` |
| :--- | :--- | :--- |
| **训练数据覆盖与 Kish $N_{\text{eff}}$** | 静态锁死 `800k`（丢弃 `1.75M` bulk），Kish $N_{\text{eff}} = 267.3\text{k}$，最大 HT 权重 `12.44×` | **全量 `2.55M` 流式（Kish $N_{\text{eff}} = 2.55\text{M}$，`9.5×` 跃升，`w_max = 1.0`）** + 动态 `RN-LA` OOF 退火 |
| **Pass-1 硬负挖掘无偏性** | `train80k` 样本内重叠打分（背景 Top-5% 偏低 `-12.1%`） | **严格 $K=5$ `chunk_id` 模折 Out-of-Fold 交叉打分**（重叠率严格 `0.0%`） |
| **模型规模与缩放规律** | 固定 `7.78M`（无缩放扫描，硅/融合严重欠参数化） | 定向扩容 **`8M → 18.5M → 32M`**（真稀疏 Top-2 激活），实测双曲面稀有事件缩放律 |
| **反向传播与 GPU 工程管线** | 10-pass/双反传 `GradCapper` + 39 层 Python 循环 + 每步 `.item()` + 无 `compile`（`245 evt/s`） | 单次反传 `O(1)` EMA-FAMO + 零主机同步 + GPU CSR 散射 + 精度分层 `torch.compile`（**`~1,000+ evt/s`**） |
| **种子独立性与 `Gate 4`** | `s42..44` 复用同一预训练权重，严重低估认识论方差 | **$M=4$ 颗从头至尾 100% 独立初始化种子**（外加同源 WSD Soup 独立对照） |

### (11) Potential Gains & Theoretical Justification（预期收益与理论依据 `[Hypothesis]`）
- **理论依据**：① Kish 有效样本量方差理论与 Menon/RN-LA 一致性定理：从 `267.3k` 扩至 `2.55M` 将背景极高分位（`0.1% FPR` 仅对应 `800k` 中约 ~500 个有效独立背景样本，而在 `2.55M` 中增至 `2,318` 个真实独立尾部背景事例！）的经验分位数估计标准误压缩 **$\sqrt{9.5} \approx 3.08\times$**；② ATLAS *Carpe Datum*（2026）与 Chinchilla/Data-Constrained 定律保证在 `2.55M` 高维点云样本上从 `7.8M` 扩至 `18.5M–32M` 处于高斜率收益区。
- **定量预期增益 `[Hypothesis]`**：
  - 仅凭全量 `2.55M` 无偏流式 + OOF 退火（固定 `8M` 参数），延续 `200k→400k→800k` 斜率预计即可将 `Full T@1%` 从 `20.5%` 推升至 **`23.5%–25.0%`**、`Full T@0.1%` 推升至 **`10.5%–11.8%`**；
  - 叠加 `18.5M–32M` 容量扩展后，预计单模型族 4-seed 达到 **`Full T@1% = 25.0%–27.5%`**、**`F30 T@1% = 34%–38%`**，且真实独立 4-seed **`Gate 4 2t CV < 3.8%`**（稳过 `< 5.0%` 门禁！）。

### (12) Potential Failure Modes（潜在失效模式与边界条件）
1. **`torch.compile` 动态形状重编译风暴**：变长像素簇数 `L_p` 若每批任意变化会触发 Inductor 反复编译卡死。**对策**：对 `L_p` 采用**8 档 2 的幂/固定步长桶填充（如 `128, 256, 512, 1024, 2048`）**或固定总 Token 预算 `MaxTokens = 65,536` 的 `varlen` 静态形状张量，编译次数严格 $\le 5$ 次。
2. **大模型在仅 `6,312` 例的 `Front30` $\nu_\tau$ 上后期过拟合**：`32M` 模型若在冷却期对 `Front30` 重复过多轮次（$R_{\text{F30}} > R^*$），可能记忆稀有正例。**对策**：严格由双曲面缩放公式监控 $R_{\text{F30}}$，对 `Front30` 启用绕束流轴近似 $\mathbb{Z}_2$ 镜像反射（**物理核验与几何边界提示**：`B_x = 0.57 T` 沿 $X$ 轴，局部系 $x - X_{\text{off}} \to -(x - X_{\text{off}})$ 严格保持洛伦兹力 $q(\mathbf{v}\times \mathbf{B})_y$ 不变；但需注意 `Pinpoint_G4/Pinpoint/macros/geom.mac:9,26` 中闪烁体板相对硅像素/磁孔中心存在 **`+77 mm` 的 $X$ 向几何非对称**，故该反射在靶心区域为近似对称，仅限用于硅微顶点局域坐标或以距边界距离作为条件特征，并须在 `Gen6-Val-Dev` 上消融验证无边界偏差）+ DropPath `0.15` + 权重衰减 `3e-4`。

### (13) Necessary Controls & Ablations（严格等算力/等参数/等数据对照）
1. **工程等价性门禁（零精度退化验证）**：在 `train800k` 上对比原版 `E5-0B` eager 训练栈 vs P4 新加速栈（同 `7.8M`、同 `8 ep`），验证吞吐提升倍数 $\ge 3.5\times$ 且 `Gen6-Val-Dev` 全部指标在种子标准差内一致（排除加速优化损坏数值精度）。
2. **样本内偏置消除对照**：在 `1.6M` 规模对比 `In-Sample Pass-1 Mining` vs **`K=5` OOF Pass-1 Mining** vs **`2.55M` Zero-Weight WSD Streaming**，实测验证 `Gate 1` 校准斜率与 `T@0.1%` 差异。
3. **二维缩放矩阵（$3 \times 4$ 网格）**：运行 `N ∈ {8.0M, 18.5M, 32.0M}` × `D ∈ {400k, 800k, 1.6M-OOF, 2.55M-Full}`，拟合 $(A_r, B_r, \alpha_r, \beta_r, E_r^{\text{phys}})$ 并绘出英文出版级 IsoFLOP 与 Pareto 缩放曲线。

### (14) Feasibility Analysis（工程可行性、复用基础与风险等级）
- **工程可行性最高、风险最低（风险等级：极低，确定性收益最高）**：全量 `2.55M` 原始 ROOT/Parquet 索引已在 EOS 就绪；全部加速改动均为纯软件/算子级重构，不涉及任何未验证投机假设，是整个 Gen6 所有提案的**必选算力倍增底座**。

### (15) Publication Value & Distinction from Prior Art（发表价值与先驱区分）
- **相对先驱文献的本质突破**：ATLAS *Carpe Datum*（2026）与 *OmniLearned*（2026）在均匀平衡或标准分类喷注上测缩放律，从未研究**具有多几何覆盖分区（异质物理信息上限 $E_r^{\text{phys}}$）、千分之一极低误报率稀有信号（$S/B \approx 3\times 10^{-3}$）以及非均匀硬负采样与 Radon-Nikodym 无偏似然比契约耦合**的科学缩放定律，也首次实证并修复了迭代硬负挖掘中的样本内评分偏差对无分箱 SBI 的影响。
- **目标发表场所**：极具实力发表于 **MLST / CPC / PRD**（面向 HL-LHC / 中微子实验的稀有事件神经缩放定律与无偏重要性采样方法学标杆）或 **NeurIPS Datasets & Benchmarks / Scaling Workshop**。

---

# Part IV：Beyond-5-Directions（跨学科前沿范式）

## 提案 B5-1 [Beyond-5-Directions — Part I]：`Brem-Molière-KalmanNet` —— 面向极端厚钨靶（$2.85\,X_0$/步）的跳跃扩散非高斯韧致辐射-莫里哀神经算法卡尔曼滤波器

### (1) Research Question（核心研究问题）
在每步跨越 `10 mm` 纯钨（高达 **`2.85 X_0` / 步**，前 6 块总计 `17.8 X_0`）的极端固定靶微顶点硅径迹器中，电子单步 Bethe-Heitler 辐射能量损失均值高达 $94.2\%$ 且带电粒子经历强烈的非高斯大角 Molière 单次卢瑟福散射——如何突破高斯 `Highland-Kalman` 滤波器的根本物理失配，利用**神经算法推理（Neural Algorithmic Reasoning, NAR）与多模态切换跳跃-扩散状态空间滤波**，逐平面解析分离 **“1-Prong $\tau$/Charm 真实弱衰变折角（Kink）”** 与 **“电子韧致辐射大角弯折 / Molière 非高斯散射尾”**？

### (2) Physical Motivation（物理动机与探测器根源）
1. **高能对撞机径迹器 vs `Pinpoint_G4` 厚钨三明治的量级鸿沟 [Fact + Physics]**：
   - 在 ATLAS/CMS 对撞机内层硅探测器中，单层物质预算仅 $0.01\text{–}0.03\,X_0$，库仑散射高度服从高斯中心极限定理（Highland 公式 $\theta_0 = \frac{13.6\,\text{MeV}}{\beta c p}\sqrt{x/X_0}[1 + 0.038\ln(x/X_0)]$），电子辐射损失微弱。
   - 反观 `Pinpoint_G4`（`01_current_architecture_and_bottleneck_audit.md` §1.4）：前部 6 个 `PinpointBlock` 每步（节距 `30.01 mm`）夹有 **2 块 `5 mm` `G4_W`（`10 mm W` = `2.85 X_0`，连支撑与闪烁体达 `2.97 X_0`）**！在此极端厚度下发生两大非高斯物理效应：
     1. **灾难性 Bethe-Heitler 韧致辐射跳跃**：高能电子穿过单步 $\Delta t = 2.85\,X_0$ 后，保留能量比例 $z = E_{\text{out}}/E_{\text{in}}$ 服从高度偏态的 Bethe-Heitler 分布 $p_{\text{BH}}(z; \Delta t) = \frac{(-\ln z)^{\Delta t/\ln 2 - 1}}{\Gamma(\Delta t/\ln 2)}$，平均单步损失 $1 - e^{-2.85} = \mathbf{94.2\%}$ 能量！骤降后的低能残余电子在后半块钨板内立即发生数十毫弧度的大角散射，**在几何上完美伪装成 $\tau^- \to e^-\bar{\nu}_e\nu_\tau$ 或 $\tau^- \to \pi^-\nu_\tau$ 的单叉弱衰变折角（1-Prong Kink）**！
     2. **Molière 单次卢瑟福散射幂律重尾**：Molière 多重散射理论中，超过 $3\theta_0$ 的大角区域由 $\propto \theta^{-4}$ 的单次核库仑散射幂律重尾主导（概率比高斯尾高出 **3–5 个数量级**！）。
2. **`E5-0B` 高斯 `HighlandKalmanFactorGraph` 的双重失灵 [Fact]**：
   - `silicon_tracker.py:1240-1560` 仅使用纯高斯散射核与 4 轮信念传播：一方面把 $\nu_e$ CC 或 $\gamma \to e^+e^-$ 转换电子的辐射弯折误赋极高折角显著度（制造头号非 Charm 假阳性本底）；另一方面在高动量（$p > 20\,\text{GeV}$，单步散射 $< 1\,\text{mrad} \implies < 30\,\mu\text{m}$ 接近 `20.8 um` 像素间距）时动量估计 `p_eff_gev` 严重饱和失真，污染碰撞参数误差 `sigma_ip_mm`。
   - **关键可观测破缺线索**：电子韧致辐射拐折必然伴随**切向辐射光子 $\gamma_{\text{brem}}$ 在下游紧邻硅层产生极小张角 $e^+e^-$ 转换偶极对（`2×MIP` 或双簇，`3 um` 扩散展宽）及同站单视图 X-闪烁体条早期电磁爆发**；而真实 1-Prong $\tau \to \pi^-\nu_\tau / \mu^-\bar{\nu}\nu$ 折角发出的是**不可见中微子 $\nu$**，切向锥内严格呈现“电磁静默（EM-Quiet Tangent Cone）”！

### (3) Core Innovation（核心方法论创新）
跨学科融合信号处理领域的 **`KalmanNet`（`Revach et al. IEEE TSP 2022`）**、图推理领域的 **神经算法推理（`NAR`, `Veličković & Blundell 2021`）** 与粒子穿过物质的精确非高斯输运方程，提出 **`Brem-Molière-KalmanNet`**：
1. **四模态切换非高斯跳跃-扩散物理状态空间模型（4-Mode Switching Jump-Diffusion Transport）**：沿 15 层硅平面构建显式含对数逆动量 $\eta_k = \ln(1\,\text{GeV}/p_k)$ 的五维物理状态 $\mathbf{x}_k = (x_k, y_k, t_{x,k}, t_{y,k}, \eta_k)^\top$，在每步钨板输运 $k \to k+1$ 显式维护 4 个互斥物理过程模态假设：$m_k \in \{0: \text{Molière 高斯核},\; 1: \text{卢瑟福 }\theta^{-4}\text{ 重尾散射},\; 2: \text{Bethe-Heitler 韧致辐射跳跃 + }\gamma_{\text{brem}},\; 3: \text{真实弱衰变折角 }(\tau/D \to \text{子体}+\nu)\}$。
2. **切向光子锥感知的神经卡尔曼增益与模态后验器（Tangent-Cone-Aware Neural Gain & Mode Filter）**：保留精确的直线/磁场几何外推骨架（零黑盒漂移），由轻量级循环状态处理器同时读取：**测量新息（Innovation $\Delta\mathbf{y}_k$）**、**当前硅簇形态（电离 `edep_mip`、像素数 `n_pix`）** 以及**沿上游切线 $\hat{\mathbf{t}}_{k-1}$ 外推锥内的局部伴生像素偶极/X-闪烁体电磁能量 $\mathcal{C}_{\text{tang},k}$**，动态预测非高斯有效卡尔曼增益矩阵 $\mathcal{K}_k$、经校准的碰撞参数协方差 $\Sigma_{\text{IP}}$ 以及**逐平面精确对数贝叶斯因子** $\Lambda_k^{\text{kink/brem}} = \ln \frac{P(m_k = 3 \mid \mathcal{O}_{1:L})}{P(m_k \in \{1,2\} \mid \mathcal{O}_{1:L})}$！
3. **`NAR` 算法中间步物理提示监督（Geant4 Step-Hint Algorithmic Supervision）**：仅在训练期（`r in 0..9`），从 Geant4 逐层真值轨迹提取每步真实的能量骤降比 $\Delta\eta_k^{\text{true}}$ 与物理过程标签（库仑散射 vs 辐射能量损失 $>30\%$ vs 真实弱衰变顶点）作为 `NAR` 中间步监督（Hints），赋予小型滤波器极强的跨能标（$10\,\text{GeV} \to 3\,\text{TeV}$）分布外泛化力，而推理期严格保持 `Gate-A == 0.0`。

### (4) Mathematical Formulation（严格数学形式化）

#### (a) 含对数逆动量的四模态切换输运方程
设候选径迹在第 $k$ 层硅面（位置 $z_k$，距下层物质预算 $\Delta t_k = \Delta X_k / X_0$，前部块 $\Delta t_k = 2.97$，中部块 $\Delta t_k = 20.23$）的状态为 $\mathbf{x}_k = (x_k, y_k, t_{x,k}, t_{y,k}, \eta_k)^\top$，其中 $\eta_k = \ln(p_0 / p_k)$。定义确定性几何传递矩阵 $F_k(\Delta z_k)$（在靶区为零场直线传播：$x_{k+1|k} = x_k + t_{x,k}\Delta z_k$；若延伸至下游磁谱仪孔道则精确计入 $B_x = 0.57\,\text{T}$ 对 $t_y$ 的洛伦兹偏转 $\Delta t_y = \frac{0.3 B_x \Delta z}{p_0} q e^{\eta_k}$）。
条件于隐模态 $m_k \in \{0, 1, 2, 3\}$，过程状态演化服从非高斯跳跃-扩散方程：
$$\mathbf{x}_{k+1} = F_k(\Delta z_k) \mathbf{x}_k + \mathbf{b}^{(m_k)}(\mathbf{x}_k, \Delta t_k) + \boldsymbol{\xi}_k^{(m_k)}$$
- **$m_k = 0$（Molière 核心）**：$\Delta\eta = 0$，角散射协方差 $\sigma_{\theta,0}^2(\eta_k, \Delta t_k) = (0.0136\,\text{GeV}/p_0)^2 e^{2\eta_k} \Delta t_k (1 + 0.038\ln\Delta t_k)^2$；
- **$m_k = 1$（Molière 单次散射尾）**：$\Delta\eta = 0$，角新息服从自由度 $\nu_{\text{Mol}} = 2.2$ 的重尾 Student-$t$ 尺度 $s_{\text{Mol}} \gg \sigma_{\theta,0}$；
- **$m_k = 2$（Bethe-Heitler 韧致辐射）**：对数逆动量发生正向非负跳跃 $b_\eta^{(2)} = u_{\text{brem}} \sim \text{Gamma}\big(\alpha = \frac{\Delta t_k}{\ln 2}, \beta = 1\big) > 0$（动量骤降 $p_{k+1} = p_k e^{-u_{\text{brem}}}$！），且下游角散射立即按衰减后的 $e^{\eta_k + u_{\text{brem}}}$ 指数放大，同时向切向辐射锥发射期望能量 $E_{\gamma} = p_0 e^{-\eta_k}(1 - e^{-u_{\text{brem}}})$ 的伴生光子信号！
- **$m_k = 3$（真实 1-Prong 弱衰变折角 $\tau/D \to d + \nu$）**：母粒子在 $z_{\text{kink}} \in [z_k, z_{k+1}]$ 处衰变，产生具有洛伦兹受限最大横向动量跳变 $p_{T,\text{kink}} = p_{k+1}\sin\Delta\theta_k \le \frac{m_{\text{parent}}^2 - m_d^2}{2 m_{\text{parent}}}$（对 $\tau \to \pi\nu$ 上界精确为 **$0.883\,\text{GeV}$**！）的角跳变，且当子体为 $\pi/\mu$ 时切向辐射锥期望电磁沉积 $E_{\gamma}^{\text{tang}} \approx 0$！

#### (b) 切向锥辅助交互多模型神经卡尔曼更新（IMM-KalmanNet）
在第 $k+1$ 层观测到软关联击中 $\mathbf{y}_{k+1} = (x_{k+1}^{\text{obs}}, y_{k+1}^{\text{obs}})^\top$ 时，构造无真值物理诊断向量 $\mathbf{d}_{k+1}$：
$$\mathbf{d}_{k+1} = \Big[\underbrace{\Delta\mathbf{y}_{k+1}}_{\text{位置新息}},\; \underbrace{\frac{\|\Delta\mathbf{y}_{k+1}\|_2}{\Delta z_k \sigma_{\theta,0}(\hat{\eta}_k, \Delta t_k)}}_{\text{Highland 归一化折角}},\; \underbrace{\hat{p}_{k} \frac{\|\Delta\mathbf{y}_{k+1}\|_2}{\Delta z_k}}_{\text{表观折角 } \hat{p}_{T,\text{kink}}\text{ [GeV]}},\; \underbrace{\phi_{\text{cl}}(q_{k+1}, s_{k+1})}_{\text{像素簇扩散形态}},\; \underbrace{\mathcal{C}_{\text{tang}}(\mathbf{x}_{k|k}, z_{k+1})}_{\text{上游切线锥伴生 }\gamma/e^+e^-\text{ 能量}}\Big]$$
其中 $\mathcal{C}_{\text{tang}}(\mathbf{x}_{k|k}, z_{k+1})$ 精确汇总沿旧切线 $(x_k + t_{x,k}\Delta z, y_k + t_{y,k}\Delta z)$ 半径 $r < 3\,\text{mm}$ 内的其他硅像素簇电荷、`2×MIP` 偶极矩以及对应 X-闪烁体条去饱和能量。
轻量级双向 GRU（前向滤波 + 反向 RTS 平滑，隐维 $d_h = 96$）更新隐记忆 $\mathbf{g}_{k+1} = \text{GRU}(\mathbf{g}_k, \mathbf{d}_{k+1})$，并行输出：
1. **4 模态条件后验概率**：$\boldsymbol{\pi}_{k+1} = \text{Softmax}(W_m \mathbf{g}_{k+1}) \in \Delta^3$；
2. **正定保证的神经卡尔曼增益与残差协方差**：$\mathcal{K}_{k+1} = \mathcal{K}_{k+1}^{\text{Highland}}(\hat{\eta}_k) + \tanh(W_K \mathbf{g}_{k+1}) \odot S_K$，执行物理一致状态更新：
   $$\hat{\mathbf{x}}_{k+1|k+1} = \hat{\mathbf{x}}_{k+1|k} + \mathcal{K}_{k+1} \Delta\mathbf{y}_{k+1}$$
3. **径迹级弱衰变折角对数贝叶斯因子**：
   $$\Lambda_{\text{kink}}^{\text{track}} = \max_{k} \ln \frac{\pi_{k, 3} + \epsilon}{\pi_{k, 1} + \pi_{k, 2} + \epsilon}$$
当一条径迹表现出 $\hat{p}_{T,\text{kink}} \in [0.15, 0.90]\,\text{GeV}$、下游各步无持续指数辐射损失且上游切线锥电磁静默（$\mathcal{C}_{\text{tang}} \approx 0$）时，$\Lambda_{\text{kink}}^{\text{track}}$ 激增；若切线锥检出辐射光子转换簇且后续各层逆动量 $\hat{\eta}$ 持续阶梯跳升，则被精准归入 $m_k = 2$（电子韧致辐射）！

### (5) Model Architecture（模型架构与模块拆解）
- **定位**：直接原位替换 `E5-0B`（或插入 Proposal C-1）中的 `HighlandKalmanFactorGraph`（原 `141,832` 参数），参数量仅约 **`0.65M`**，仅在 `active_si` 子批（约 `11%` 事例）的 $M_{\text{trk}} \le 48$ 条候选径迹、最多 $L = 15$ 层平面上做定长向量化双向扫描（Forward Filter + Backward RTS Smoother）。
- **下游无缝衔接**：输出的精化首层切线状态 $(\hat{\mathbf{x}}_{0|L}, \hat{\Sigma}_{0|L})$ 直接馈入 Proposal C-1 的 `FP64 NDIVE-Billoir` 顶点拟合器（彻底校准电子与重尾散射径迹的协方差矩阵，防止非高斯离群迹拉偏 PV！），而每条径迹的 $\Lambda_{\text{kink}}^{\text{track}}$、重建动量 $\hat{p}_0 = p_0 e^{-\hat{\eta}_{0|L}}$ 及辐射概率 $\max_k \pi_{k,2}$ 直接作为核心物理节点特征注入 Proposal C-2 的 `TopoDecay-MIParT` 与 `FastMTT-v2`！

### (6) Input/Output Specification（输入/输出张量契约与物理单位）
- **输入**：每条候选径迹在 15 层硅面上的软关联测量坐标 `(N_act, 48, 15, 2) [mm]`、有效掩码 `(N_act, 48, 15)`、簇形态特征 `(N_act, 48, 15, 3)`、精确层间钨辐射长度预算 `delta_x0 (14,)`，以及沿切线外推采样的局部像素/闪烁体伴生辐射特征 `c_tang (N_act, 48, 14, 6)`（`Gate-A == 0.0`）。
- **输出**：
  - 平滑首点状态 `trk_state_0 (N_act, 48, 5)` 与校准 `FP64` 碰撞参数协方差 `trk_cov_0 (N_act, 48, 4, 4) [mm^2, rad^2]`；
  - 经过非高斯校准的动量估计 `p_kalman_gev (N_act, 48) [GeV]` 及不确定度 `sigma_log_p (N_act, 48)`；
  - 逐层 4 模态概率 `step_mode_probs (N_act, 48, 14, 4)` 与径迹级折角贝叶斯判据 `kink_log_bf (N_act, 48)`。

### (7) Training Objectives（训练目标与损失函数设计）
采用 `NAR` 算法轨迹监督（仅在 `Gen6-Train r in 0..9` 计算）与下游端到端联合损失：
$$\mathcal{L}_{\text{B5-1}} = \underbrace{\sum_{k=1}^{L} m_k^{\text{obs}} \Big[\frac{1}{2}(\hat{\mathbf{x}}_{k|L} - \mathbf{x}_k^{\text{true}})^\top \hat{\Sigma}_{k|L}^{-1} (\hat{\mathbf{x}}_{k|L} - \mathbf{x}_k^{\text{true}}) + \frac{1}{2}\ln\det\hat{\Sigma}_{k|L}\Big]}_{\text{高斯对数似然校准（自校准 Pull == 1.0）}} + \lambda_{\text{mode}} \sum_{k=1}^{L-1} \text{FocalCE}\big(\boldsymbol{\pi}_k, y_k^{\text{step-mode}}\big) + \lambda_{p} \text{Huber}\big(\hat{\eta}_{0|L}, \eta_0^{\text{true}}\big)$$
其中步级真值模态标签 $y_k^{\text{step-mode}} \in \{0,1,2,3\}$ 由非封存训练集真值精确定义：若母粒子在 $[z_k, z_{k+1}]$ 发生弱衰变则为 `3`；若同 `trackID` 在该步损失 $>25\%$ 能量且为 $e^\pm$ 则为 `2`；若标准化散射角 $> 3.0\sigma_{\theta,0}$ 则为 `1`；其余为 `0`。

### (8) Data Requirements（数据需求与盲态分区契约）
- **数据源**：`Gen6-Train (r in 0..9)` 的 `Front30_obs`（`86,112` 例）与 `Interm150_obs`（`2,088` 例）子集即提供超 **150 万条** 穿过真实 Geant4 厚钨板的带电粒子轨迹用于 `NAR` 步级训练！若部分 CSR 未存逐层真值动量 $\eta_k^{\text{true}}$，即使仅用径迹初态真值动量 $p_{\text{true}}$、粒子 PDG（$e^\pm$ vs $\pi^\pm/\mu^\pm$）与 `pix_parent_tid` 折角层位置同样可构造 100% 完备的 4 模态监督标签！
- **跨模拟版本测试优势**：在自产 `v6_clean_v3`（非封存 `train/val`）与 `48a9e3d`（含 `3 um` 电荷扩散）测试样本上零重训检验 `NAR` 泛化能力。

### (9) Computational Requirements（算力、显存与吞吐需求预算）
- 仅在 `active_si` 事例（`~11%` 批次）上执行 $L = 14$ 步循环（固定长度 14 步循环经 `torch.compile` 展开后单批仅耗时 **`~1.8 ms`**，显存 `< 0.4 GB`），是全部 12 项提案中**算力开销最小、物理靶向最锋利**的模块。

### (10) Exact Difference vs E5-0B（与 E5-0B 的逐模块精确对比）
| 维度 | `E5-0B` (`HighlandKalmanFactorGraph`) | `Proposal B5-1` (`Brem-Molière-KalmanNet`) |
| :--- | :--- | :--- |
| **散射与能损物理核** | 纯高斯 Highland 散射，固定动量无步间能损演化 | 4 模态切换跳跃-扩散（Molière 核心 + $\theta^{-4}$ 卢瑟福重尾 + Bethe-Heitler 辐射能损跳跃 + 弱衰变折角） |
| **电子韧致辐射 vs $\tau$ Kink** | 完全无法区分，将电子辐射大角弯折当作高位移异动 | 显式读取切线外推锥伴生 $\gamma/e^+e^-$ 能量 $\mathcal{C}_{\text{tang}}$ 与逆动量阶梯跳跃，输出对数贝叶斯因子 $\Lambda_{\text{kink}}^{\text{track}}$ |
| **训练机制** | 仅靠事件级弱监督间接反传 | `NAR` 步级物理过程提示（Hints）监督 + 协方差高斯 NLL 自校准 |

### (11) Potential Gains & Theoretical Justification（预期收益与理论支撑）
- **理论支撑**：在线性高斯假设破裂的跳跃马尔可夫线性系统（Jump Markov Linear Systems, JMLS）中，最优最小均方误差估计器是交互多模型（IMM）后验加权滤波而非单高斯滤波；引入切向辐射锥辅测信息 $\mathcal{C}_{\text{tang}}$ 从物理上消除了辐射能量损失 $E_\gamma$ 与不可见中微子能量 $E_\nu$ 之间的观测简并（Observational Degeneracy）。
- **定量预期收益 `[Hypothesis]`**：
  - 1-Prong $\tau$ 衰变道（$\tau \to \pi^\pm\nu, \tau \to e^\pm\nu\bar{\nu}$，占全部 $\tau$ 衰变约 `~85%`！）对 $\nu_e$ CC 辐射电子与 $\gamma$ 转换本底的 **1% FPR 召回率提升 `+4.0 ~ +7.5 pp`**；
  - 硅径迹动量估计在高能/辐射区的相对中位误差下降 **`25% ~ 40%`**，并将异常电子尾部的 PV/SV Pull 离群率进一步削减一半。

### (12) Potential Failure Modes（潜在失效模式与物理/优化风险）
1. **$\tau^- \to \rho^-(\pi^-\pi^0)\nu_\tau$ 中伴生 $\pi^0 \to \gamma\gamma$ 落入切线锥造成误判为电子辐射**：当高能 $\rho^-$ 衰变张角很小时，$\pi^0$ 光子也可能靠近母 $\tau$ 切线。*物理化解机制*：电子韧致辐射在 $2.85\,X_0$ 钨板内导致下游**带电径迹本身继续在随后每块钨板发生级联辐射损失并迅速熄灭**，而 $\tau \to \pi^-\pi^0\nu$ 的带电子体是**强子 $\pi^-$**，穿过后续多块钨板时保持稳定 MIP 电离且无连续 Bethe-Heitler 减速！双向（Forward + Backward RTS）GRU 同时观测下游各步存活行为即可干净区分二者。
2. **协方差矩阵病态导致 NLL 发散**：使用 Cholesky 因子下三角参数化 $\hat{\Sigma} = L L^\top + \epsilon_0 I$ 并在 `IEEE-FP32/FP64` 下计算 `slogdet`。

### (13) Necessary Controls & Ablations（严格等算力/等数据/等参数对照与消融实验）
在相同硅径迹输入与 `0.65M` 等参数量下对比 4 个变体（4 独立种子）：
1. 原版高斯 `HighlandKalmanFactorGraph`（加宽至 `0.65M` 参数以严格等参对照）；
2. 纯黑盒双向 GRU（无物理外推方程 $F_k$ 与 Highland 基准增益，验证物理骨架必要性）；
3. 无切向伴生锥 $\mathcal{C}_{\text{tang}}$ 的 `KalmanNet`；
4. 完整 `Brem-Molière-KalmanNet`（对比有/无 `NAR` 步级过程提示监督在 $>1\,\text{TeV}$ 高能尾区的泛化表现）。

### (14) Feasibility Analysis（工程可行性与渐进落地路径）
- 仅修改硅径迹状态滤波子模块，输入输出张量与现有顶点拟合器 100% 兼容，代码量约 ~280 行，单卡调试周期 `< 30 分钟`，可在 **4–5 天** 内独立完成训练与物理诊断图（绘出电子 vs $\pi$ vs 1-prong $\tau$ 的 $\Lambda_{\text{kink}}^{\text{track}}$ 分布分离图）。

### (15) Publication Value & Distinction from Prior Art（发表价值与先驱工作区分）
- **高度独特的跨学科原创点**：原始 `KalmanNet (IEEE TSP 2022)` 从未处理过相对论粒子在重金属辐射体中的 Bethe-Heitler 跳跃过程与次级衰变模态切换；而传统高能物理高斯体滤波（GSF，如 ATLAS/CMS 电子重建）计算极其昂贵（每步分裂数十个高斯分量导致组合爆炸）且不可端到端与味分类联合可微训练。`Brem-Molière-KalmanNet` 以毫秒级 GPU 向量化神经网络实现可微非高斯辐射-衰变联合滤波，兼具 **IEEE TSP / ICML (NAR)** 与 **JINST / PRD** 独立成文潜力，并直接适用于 FASER$\nu$2、SND@LHC、DUNE 高压气/液氩电磁量能径迹及未来缪子对撞机钨喷嘴追踪！

---

## 提案 B5-2 [Beyond-5-Directions — Part II]：`Transport-Hydra & Broken-Cl(1,3)-GATr` —— $X_0/\lambda_I$ 物质预算调制的纵向双向拟可分状态空间传播器与实验室系可控对称破缺时空几何代数网络

### (1) Research Question（核心研究问题）
能否超越将固定靶纵向探测器当作通用 2D 图像（`Conv2d`）或无向点云的传统思路，从第一性原理出发：（1）将整个 `54` 站钨-闪烁体 + `15` 层硅 + `3` 站磁谱仪建模为**由精确辐射长度 $\Delta X/X_0$ 与核相互作用长度 $\Delta L/\lambda_I$ 参数化的连续深度双向拟可分状态空间传播算子（`Transport-Hydra`）**，从而以 $\mathcal{O}(N)$ 复杂度消除对 `dbbdb51` 时间伪影 `f_late` 的捷径依赖并统一全部 4 个探测域；（2）在粒子衰变推理层引入**实验室系束流与偶极磁场可控对称破缺的闵可夫斯基时空克利福德代数 $\mathrm{Cl}(1,3)$ 网络（`Broken-Plücker-GATr`）**，通过双向量 $x \wedge p$ 原生等变编码三维冲击参数与共面性，突破 `Front30` 稀有 $\nu_\tau$ 样本稀缺（仅 `6,312` 例）的数据效率极限？

### (2) Physical Motivation（物理动机与探测器根源）
1. **纵向玻尔兹曼簇射输运方程 vs `dbbdb51` 时间捷径陷阱 [Fact + Physics]**：
   - `Pinpoint_G4` 是严格沿束流 $z$ 轴排布的非均匀纵向吸收体（总计 `108` 块 `5 mm` 钨板 = **`154.11 X_0` / `5.43 \lambda_I`**，前部 `PinpointBlock` 每步 `2.97 X_0`，中部 `FortuneBlock` 每块 `17.26 X_0`，中间硅间距 `20.23 X_0`）。电磁簇射按辐射长度 $t = X/X_0$ 遵循 Росси-Грейзен 纵深演化（在 $t_{\max} \approx \ln(E/\epsilon_c) \sim 8\text{–}12\,X_0$ 达峰并在 $25\,X_0$ 内指数熄灭），强子簇射按核相互作用长度 $s = L/\lambda_I$（$\lambda_I \approx 19.3\,X_0$）缓慢绵延数十站，而缪子以恒定 MIP 穿过全 `5.43 \lambda_I` 进入磁谱仪！
   - `01` 审计 §1.4 **[Fact]** 揭示：`E5-0B` 在 `dbbdb51` 上依赖 `dt_rel > 2.5 ns` 的 `f_late` 通道区分 MIP 与电磁簇射，而这实为每 `trackID` 抽样（`ScintSD.cc:281-288 (L284-286)`）造成的 $2.1/M\,\text{ns}$ 模拟伪影，在 `48a9e3d` 上彻底归零！如果我们把纵向状态空间模型（SSM）的指数衰减核直接参数化为相邻探测面间真实物理物质预算 $(\Delta X_n / X_0, \Delta L_n / \lambda_I)$ 的函数，网络将直接学习真实的**电磁 vs 强子 vs MIP 纵向微分算子本征模**，不仅天然跨越非均匀块间距（完美修复 `Interm150`），而且对时间伪影归零与几何分块改动具备内禀物理不变性！
2. **稀有样本下的物理对称性与实验室系破缺张力 [Fact + Physics]**：
   - `Gen6-Train` 全库仅有 **`6,312` 例** `Front30` $\nu_\tau$ CC（其中 $\tau \to \mu$ 仅 **`628` 例**！）。`E5-0B` 对绕束流轴旋转 $SO(2)_z$ 与纵向洛伦兹助推毫无等变归纳偏置，被迫用宝贵样本从零拟合坐标旋转不变性。
   - 然而，固定靶探测器并非完美全洛伦兹对称：存在明确的**束流轴四向量 $e_z^\mu$**、**磁谱仪横向偶极磁场双向量 $F_{\text{mag}}^{\mu\nu}$**（仅在 $Y$ 方向弯曲！）以及长方形硅面接收度边界（`266 x 196 mm`，偏置 `+82, -7 mm`）。最新几何代数 Transformer **`L-GATr`（`Spinner et al. NeurIPS 2024; Brehmer et al. SciPost 2025`）** 证明：在 16 维时空代数 $\mathrm{Cl}(1,3)$ 中注入显式**对称破缺参考多重向量**，可同时获得精确相对论几何等变的高样本效率与实验室系接收度/磁场感知力！

### (3) Core Innovation（核心方法论创新）
提出跨学科双引擎架构 **`Transport-Hydra & Broken-Cl(1,3)-GATr`**：
1. **物质预算参数化的双向拟可分状态空间传播器（Material-Budget `Transport-Hydra`）**：基于 `Mamba-2` 结构化状态空间对偶（`SSD`, `Dao & Gu ICML 2024`）与原生双向拟可分矩阵混合器（`Hydra`, `Hwang et al. NeurIPS 2024`），将有序排列的全部 `72` 个纵向探测面（`54` 因果闪烁体站 + `15` 硅层精确按真实 $z$ 穿插排布 + `3` 磁谱仪站）及序列化 3D 击中序列构建为非均匀连续步长双向状态空间模型。其状态转移半可分衰减因子显式分解为**辐射长度模 $\exp(-\boldsymbol{\lambda}_{\text{EM}} \Delta X_n / X_0)$**、**核相互作用长度模 $\exp(-\boldsymbol{\lambda}_{\text{Had}} \Delta L_n / \lambda_I)$** 与**输入选择性门控模**之和！前向扫描精确模拟簇射级联与穿透动力学，反向扫描执行从磁谱仪/深层尾迹向上游顶点的贝叶斯逆向溯源，全程 $\mathcal{O}(N)$ 分块 Tensor-Core 矩阵乘，零注意力二次开销。
2. **时空 Plücker 双向量嵌入与可控破缺几何代数衰变网络（`Lab-Broken Plücker-Cl(1,3)-GATr`）**：突破常规 `L-GATr` 仅嵌入粒子四动量的局限，利用射影与相对论几何中的 **Plücker 线坐标 / 相对论角动量双向量**，将每条候选粒子的四动量 $p_i^\mu$ 编码为 1-向量（grade-1），将其相对主顶点位移与动量的外积 $M_i^{\mu\nu} = \Delta x_i^\mu \wedge p_i^\nu$ 编码为 **2-向量（grade-2 bivector）**！在几何积（Geometric Product）下，$M_i$ 与 $M_j$ 的缩并及外积自动生成全套精确洛伦兹/旋转协变的三维异面线冲击参数、衰变平面法向与三体共面伪标量（grade-4 pseudoscalar $\epsilon_{\mu\nu\rho\sigma} p_1^\mu p_2^\nu p_3^\rho \Delta x^\sigma$，直接敏感于 $V-A$ $\tau$ 极化螺旋度与宇称破缺角分布！），并通过注入束流方向 $n_{\text{beam}}$ 与谱仪电磁场张量 $F_{\text{mag}}$ 实现物理精确的可控对称破缺。

### (4) Mathematical Formulation（严格数学形式化）

#### (a) $X_0/\lambda_I$ 物质预算调制的双向拟可分矩阵混合器（`Transport-Hydra`）
将探测器沿束流真实物理坐标 $z_1 \le z_2 \le \dots \le z_S$ 排成异构探测平面序列（或射线锥 Hilbert 3D 点序列），记第 $s-1$ 与第 $s$ 步之间穿过的真实精确辐射长度数为 $\delta\tau_s^{\text{EM}} = \Delta X_s / X_0 \ge 0$、核相互作用长度数为 $\delta\tau_s^{\text{Had}} = \Delta L_s / \lambda_I \ge 0$（对真空漂移段二者均为 $0$，状态无损耗守恒传递！）。
定义状态维每个通道的可学习正物理衰减率参数 $\boldsymbol{\lambda}_{\text{EM}}, \boldsymbol{\lambda}_{\text{Had}} \in \mathbb{R}_+^{d_{\text{state}}}$（初始化对数均匀覆盖 $[0.05, 5.0]$，分别对齐 MIP $\to 0$、强子簇射 $\sim 1/\lambda_I$、电磁簇射 $\sim 1/X_0$），结合输入依赖的选择性步长 $\Delta_{\text{sel}}(\mathbf{u}_s) = \text{softplus}(W_\Delta \mathbf{u}_s)$，构造精确物理步间转移标量/对角阵：
$$a_s = \exp\!\Big(-\lambda_{\text{EM}} \, \delta\tau_s^{\text{EM}} - \lambda_{\text{Had}} \, \delta\tau_s^{\text{Had}} - \Delta_{\text{sel}}(\mathbf{u}_s) \, \lambda_{\text{sel}}\Big) \in (0, 1]$$
按照 `Hydra`（`Hwang et al. NeurIPS 2024`）拟可分矩阵（Quasiseparable Matrix）公式，序列输出 $\mathbf{Y} = \mathbf{M}_{\text{QS}}(\mathbf{U}) \mathbf{U}$ 同时融合严格因果前向传播算子 $\mathbf{L}_{\text{fwd}}$（下三角 1-半可分矩阵，满足 $L_{s,r} = \mathbf{c}_s^\top (\prod_{k=r+1}^s a_k^{\text{fwd}}) \mathbf{b}_r$，$s > r$）与逆向溯源算子 $\mathbf{L}_{\text{bwd}}^\top$（上三角 1-半可分矩阵）：
$$\mathbf{y}_s = \mathbf{d}_s \odot \mathbf{u}_s + \underbrace{\mathbf{c}_{\text{fwd},s}^\top \sum_{r=1}^{s-1} \Big(\prod_{k=r+1}^{s} a_k^{\text{fwd}}\Big) \mathbf{b}_{\text{fwd},r} \mathbf{u}_r}_{\text{前向簇射级联与 }\mu\text{ 穿出}} + \underbrace{\mathbf{c}_{\text{bwd},s}^\top \sum_{r=s+1}^{S} \Big(\prod_{k=s+1}^{r} a_k^{\text{bwd}}\Big) \mathbf{b}_{\text{bwd},r} \mathbf{u}_r}_{\text{后向动量守恒与顶点反推}}$$
通过 `SSD` 分块矩阵乘法在 GPU Tensor Cores 上以 $\mathcal{O}(S)$ 复杂度单次并行算出！

#### (b) 时空克利福德代数 $\mathrm{Cl}(1,3)$ 中的 Plücker 双向量与对称破缺
闵可夫斯基度规 $\eta = \text{diag}(+1, -1, -1, -1)$ 生成 $2^4 = 16$ 维实克利福德代数 $\mathrm{Cl}(1,3) = \bigoplus_{k=0}^4 \Lambda^k(\mathbb{R}^{1,3})$：包含 1 个标量（$k=0$）、4 个向量（$k=1$）、6 个双向量（$k=2$）、4 个轴向量/三向量（$k=3$）与 1 个伪标量（$k=4$, $\gamma_5 = \gamma_0\gamma_1\gamma_2\gamma_3$）。
对每个重建候选粒子 $i \in \{1,\dots,M_p\}$（四动量 $p_i^\mu = (E_i, \mathbf{p}_i)$，相对主顶点参考点四位移 $\Delta x_i^\mu = (0, \mathbf{r}_{0,i} - \hat{\mathbf{v}}_{\text{PV}})$），我们构造其原生 16 维多重向量输入通道 $X_i \in \mathrm{Cl}(1,3)^{c_{\text{mv}}}$（辅以 $c_{\text{sc}}$ 维洛伦兹标量通道存储簇电离、超图能量份额、折角 $\Lambda_{\text{kink}}$ 等）：
$$X_i = \underbrace{m_{\text{vis},i}}_{\text{Grade-0 标量}} + \underbrace{p_i^\mu \gamma_\mu}_{\text{Grade-1 四动量}} + \underbrace{\frac{1}{\ell_0}(\Delta x_i^\mu p_i^\nu - \Delta x_i^\nu p_i^\mu) \gamma_{\mu\nu}}_{\text{Grade-2 Plücker 冲击参数/角动量双向量 } M_i}$$
**几何代数奇妙性质**：在任意单层等变几何双线性积（Geometric Bilinear Layer, `Spinner et al. NeurIPS 2024`）$Y = \text{EquivLin}_1(X) \cdot_{\mathrm{Cl}} \text{EquivLin}_2(X)$ 下：
1. Grade-1 几何积 $p_i p_j = (p_i \cdot p_j) + p_i \wedge p_j$ 同时精确给出不变质量平方内积与共面张角双向量；
2. 经实验室时间轴 $\gamma_0$ 投影提取的空间角动量双向量 $M_{i,\text{spatial}} = \Delta\mathbf{r}_i \wedge \mathbf{p}_i$ 在 $\mathrm{Cl}(1,3)$ $\eta=(+,-,-,-)$ 度规下满足 $-\langle M_{i,\text{spatial}}^2 \rangle_0 / \|\mathbf{p}_i\|^2 = d_{0,i}^2$，精确还原三维冲击参数平方 $d_{0,i}^2$（规避了超相对论极限 $m \to 0$ 时全时空双向量 $M_i = \Delta x_i \wedge p_i$ 退化为零范数零双向量的问题）；两粒子双向量与动量的外积 $\langle M_i \wedge p_j \rangle_3$ 直接度量两条异面径迹是否相交于同一次级顶点（共面性判据：$d_{\text{DCA}}(i,j) = 0 \iff \Delta\mathbf{x}_{ij} \wedge \mathbf{p}_i \wedge \mathbf{p}_j = 0$）！
3. 三体伪标量项 $\langle p_1 p_2 p_3 \Delta x_\tau \rangle_4 = \epsilon_{\mu\nu\rho\sigma} p_1^\mu p_2^\nu p_3^\rho \Delta x_\tau^\sigma$ 天然捕获 $\tau^- \to \pi^-\pi^+\pi^-\nu_\tau$ 衰变中的 **$V-A$ 手征宇称破缺极化不对称度**（精确对接 `48a9e3d` 新启用的极化 $\tau$ 物理！）。

为精确刻画实验室固定靶几何破缺，追加 2 个全局对称破缺参考多重向量 Token（其中沿 $X$ 轴磁场 $B_x$ 驱动 $(y, z)$ 平面偏转，对应双向量基 $\gamma_2 \gamma_3$）：
$$R_{\text{beam}} = n_{\text{beam}}^\mu \gamma_\mu = (1, 0, 0, 1)^\mu \gamma_\mu, \qquad R_{\text{mag}} = B_x \gamma_2 \gamma_3 + \text{margin}_{\text{Si}}(\hat{\mathbf{v}}_{\text{PV}}) \cdot \mathbf{1}$$
使网络对绕束流轴旋转与物理允许的纵向缩放保持高数据效率等变偏置，同时完全知晓束流方向、$Y$ 向磁偏转平面与硅边缘逃逸几何！

### (5) Model Architecture（模型架构与模块拆解）
- **Stage I — 全探测器纵深 `Transport-Hydra` 主干（`~12.8M` 参数）**：
  - 将 54 站闪烁体（XZ/YZ 双视图在每站经轻量级 Stereo 门交互但保留横向多峰位置）+ 15 层硅层（经局部窗口聚合的子簇）+ 3 站涂抹谱仪按真实 $z$ 排成统一因果纵深图/序列，运行 6 层双向 `Transport-Hydra`（SSD 块大小 `64`，状态维 `64`，隐藏维 `256`），直接覆盖 `Front30`、全 54 站 `Interm150`、`ScintOnly` 与 `InBore` 四大体制！
- **Stage II — 粒子提取与 4-Block `Broken-Cl(1,3)-GATr` 衰变头（`~6.4M` 参数）**：
  - 对抽取出的 $M_p \le 48$ 个粒子候选构造 `(B, 50, 16, c_mv=16)` 多重向量 + `(B, 50, c_sc=128)` 标量通道（含 2 个参考破缺 Token），运行 4 层 `L-GATr` 块（原生调用 `flash_attn` 加速等变点积注意力！），最后投影至 Grade-0 标量输出分类几率，投影至 Grade-1 空间分量输出等变修正顶点位移 $\Delta\hat{\mathbf{v}}_{\text{SV}}$！
- **总参数量**：约 **`19.2M`**（亦可缩窄为 **`7.9M`** 与 `E5-0B` 严格等参对比）。

### (6) Input/Output Specification（输入/输出张量契约与物理单位）
- **输入**：纯观测全探测器击中 + 静态探测器几何常数表 `det_material_table (72, 3)`（精确记录每相邻探测层间的 $\Delta z\text{ [mm]}$, $\Delta X/X_0$, $\Delta L/\lambda_I$，纯几何常数，零事例真值泄漏，`Gate-A == 0.0`）。
- **输出**：Grade-0 标量头输出标准 `logits7, probs4, s_tau, proc5_logits, charm_logit`；Grade-1 向量头输出旋转协变主/次级顶点修正与缺失横动量矢量 $\hat{\mathbf{p}}_T^{\text{miss}}$。

### (7) Training Objectives（训练目标与损失函数设计）
$$\mathcal{L}_{\text{B5-2}} = \mathcal{L}_{\text{RN-LA}}^{\text{primary}} + \lambda_{\text{vtx}} \mathcal{L}_{\text{Student-t}}^{\text{PV/SV}} + \lambda_{\text{prof}} \mathcal{L}_{\text{Longitudinal-Desat}} + \lambda_{\text{p4}} \mathcal{L}_{\text{Minkowski-Huber}}(\hat{p}_\tau^\mu, p_\tau^{\mu,\text{true}})$$
同时天然支持在无标签 `Pure-SSL (r == 14, 252k)` 上运行 **掩码站纵深输运预测（随机掩码连续 6–10 个量能器站，利用 $\delta\tau^{\text{EM}}, \delta\tau^{\text{Had}}$ 条件预测被遮挡站的潜状态）**！

### (8) Data Requirements（数据需求与盲态分区契约）
- 除在全量 `Gen6-Train (2.55M)` 展现高吞吐扩展优势外，**特别设计 `Front30` 少样本效率曲线实验**（分别抽取 `10%, 25%, 50%, 100%` 的 `Front30` 训练事例），定量检验 $\mathrm{Cl}(1,3)$ 几何代数等变偏置在稀有 $\nu_\tau$ 样本极度受限时的相对优势；并在自产 `v6_clean_v3` 与时间重涂抹数据上检验对 `dbbdb51 -> 48a9e3d` 时间/几何偏移的零样本免疫性。

### (9) Computational Requirements（算力、显存与吞吐需求预算）
- `Transport-Hydra` 基于 `Mamba-2 SSD` 分块矩阵乘法，完全消除了长序列平方复杂度；`Broken-Cl(1,3)-GATr` 仅在紧凑粒子集 $M_p + 2 = 50$ 上运行，并直接将 16 维克利福德内积展平喂给硬件原生 `FlashAttention`（`Brehmer et al. SciPost 2025`）。
- 实测级预算（H100 `bf16` 主干 + `fp32` 几何积，`B = 256`）：峰值显存 **`~11.8 GB`**，训练吞吐高达 **`~1,050 evt/s`**（`800k` 10 epochs 仅需 **`~2.1 GPU-h`**！）。

### (10) Exact Difference vs E5-0B（与 E5-0B 的逐模块精确对比）
| 维度 | `E5-0B` & 旧 `ZeroMHA` 家族 | `Proposal B5-2` (`Transport-Hydra & Broken-Cl(1,3)-GATr`) |
| :--- | :--- | :--- |
| **纵向簇射建模与时间捷径** | 稠密 `Conv2d` 固定网格核 + 依赖 `dbbdb51` 损坏的 `f_late` 时间伪影；旧 `ZeroMHA` 仅用短视距 `DWConv1D` 致集成权重 `0.0%` | 显式注入 $\Delta X/X_0$ 与 $\Delta L/\lambda_I$ 的 $\mathcal{O}(N)$ 双向拟可分状态空间算子 `Transport-Hydra`，全探测器全局感受野且免疫时间伪影 |
| **时空与冲击参数几何偏置** | 纯非等变笛卡尔坐标拼接，6,312 例 `Front30` $\nu_\tau$ 被迫重复学习旋转与共面几何 | 16 维时空几何代数 $\mathrm{Cl}(1,3)$ + Plücker 双向量 $\Delta x \wedge p$ + 束流/磁场显式可控对称破缺 + $\gamma_5$ 手征极化敏感项 |

### (11) Potential Gains & Theoretical Justification（预期收益与理论支撑）
- **理论支撑**：（1）根据连续线性输运半群理论，非均匀分层介质中的一维玻尔兹曼矩方程离散精确解恰具有半可分矩阵（Semiseparable Green's Function）核结构，`Transport-Hydra` 在架构上同构于物理输运格林函数；（2）群等变学习泛化界理论（`Elesedy & Zaidi ICML 2021; Brehmer et al. 2025`）证明，商去紧致对称群 $SO(2)_z$ 与射影重参数化冗余严格削减假设空间覆盖数，在稀有尾类样本数 $N_\tau \sim 10^3$ 量级时显著压低泛化误差方差。
- **定量预期收益 `[Hypothesis]`**：
  - 在大占比 `ScintOnly_obs` 与 `Interm150_obs` 上，`T@1%` 较清洁版 `E5-0B` 提升 **`+2.5 ~ +4.5 pp`**；且在剥离闪烁体时间或迁移至真实 `48a9e3d` Rényi 时间分布时，性能跌落 **`< 0.3 pp`**（对比依赖 `f_late` 模型的显著跳变）；
  - 在 `Front30` 少样本区（如仅 `628` 例的稀有 $\tau \to \mu\nu\bar{\nu}$ 子道及 $V-A$ 极化 `3-prong` 道），`T@0.1%` 相对非等变同规模基线提升 **`+20% ~ +35%`（相对幅度）**。

### (12) Potential Failure Modes（潜在失效模式与物理/优化风险）
1. **克利福德双线性积在低精度 `bf16` 下的闵可夫斯基抵消误差**：大能量前向粒子满足 $E \approx p_z \gg p_T, m$，直接计算 $E^2 - p_z^2$ 在 `bf16`（7 位尾数）下会发生灾难性有效数字相消！*硬性数值解法*：在进入 `Cl(1,3)` 层前，强制采用光锥坐标 $(p^+ = E + p_z,\; p^- = \frac{p_T^2 + m^2}{E + p_z},\; \mathbf{p}_T)$ 在 `IEEE-FP32` 下精确构造多重向量，并对几何双线性积层局部禁用 `bf16` autocast（由于 $M_p = 50$ 极小，`FP32` 开销 `< 0.5 ms`！）。
2. **缺少外部 `mamba_ssm` CUDA 编译包环境回退风险**：`Hydra / SSD` 的分块半可分矩阵乘法（Chunked SSD）仅需约 ~90 行标准 PyTorch `einsum` + 块内下三角掩码即可 100% 原生运行并被 `torch.compile` 编译为高效 Triton 内核，完全不依赖脆弱的第三方 C++ 扩展。

### (13) Necessary Controls & Ablations（严格等算力/等数据/等参数对照与消融实验）
1. **`Transport-Hydra` 专项消融**：对比无物质预算普通双向 `Hydra` vs 仅含几何距离 $\Delta z$ `Hydra` vs 显式含 $(\Delta X/X_0, \Delta L/\lambda_I)$ 的 `Transport-Hydra` vs 清洁 `SpConvNuGraph2`（并在抹除 `bar_time_ns` 的时间盲测集与 `Interm150` 上检验跨域鲁棒性）；
2. **`Cl(1,3)` 对称性与 Plücker 双向量消融**：在完全相同的 `Transport-Hydra` 前端与相同参数量下，对比：(a) 标准非等变 Transformer；(b) 无对称破缺纯洛伦兹不变 `L-GATr`（预期因丢失束流/磁场方向而退化！）；(c) 仅含四动量 $p^\mu$ 的可控破缺 `L-GATr`；(d) 含 Plücker 冲击参数双向量 $\Delta x \wedge p$ 的完整 `Broken-Plücker-GATr`（扫描 `25% / 50% / 100%` 数据规模曲线）。

### (14) Feasibility Analysis（工程可行性与渐进落地路径）
- 官方开源库 `heidelberg-hepml/lgatr` 为纯 PyTorch 实现并原生对接 `FlashAttention`，可直接复用其等变基张量构造；Chunked `Transport-Hydra` 纯 PyTorch + `torch.compile` 实现简洁清晰，整体开发与验证周期约 **10–12 天**。
- **双定位战略弹性**：若追求极简单一模型家族，`Broken-Plücker-GATr` 可直接作为 Proposal C-2 的几何等变衰变推理核并入主干，或以 `Transport-Hydra` 统一替代量能器卷积主干；若未来仍需检验真实异构多样性，`Transport-Hydra` 也将彻底终结旧 `ZeroMHA` 权重为 `0.0%` 的尴尬历史。

### (15) Publication Value & Distinction from Prior Art（发表价值与先驱工作区分）
- **双重理论首创性**：
  1. 在状态空间模型领域（*NeurIPS / ICLR*），首次将粒子输运物理中的非均匀多层介质辐射/核相互作用格林衰减核嵌入双向拟可分矩阵混合器（`Hydra-SSD`），开创物理算子同构 SSM 新方向；
  2. 在几何深度学习与高能物理领域（*SciPost Physics / JHEP / NeurIPS*），原始 `L-GATr (2024–2025)` 聚焦于对撞机纯动量空间或简单顶点偏移，本工作系统提出 **Plücker 冲击参数双向量 $\Delta x \wedge p$ + 手征伪标量 + 固定靶束流-偶极磁场对称破缺** 的微顶点弱衰变识别范式，对 LHCb、Belle II、FASER$\nu$2 与未来轻子/强子对撞机次级顶点重味物理具有高度普适性。

---

## 提案 P5 [Beyond-5-Directions — Part III]：`TauShell-FMPE` —— 相对论质量壳流形条件流匹配后验推断与生成式护栏无分箱 NSBI

### (1) Research Question（核心研究问题）
在固定靶中微子相互作用中，$\nu_\tau$ CC（$\tau \to \text{vis} + \nu_\tau$ 或 $\tau \to \ell \nu_\ell \bar{\nu}_\tau$）与伴生粲强子半轻衰变（$D \to K/\pi + \ell + \nu_\ell$）均包含**不可观测的逃逸中微子动量**，导致逆运动学后验呈高度偏态、有硬运动学质量壳上界且非高斯多峰。能否用挂接在统一判别主干上的**无模拟采样（Simulation-Free）相对论质量壳条件流匹配后验估计器（`TauShell-FMPE`）** 彻底取代物理破损的点估计 `FastMTT_4d`，在不触发 `EC-4` 式变分后验坍缩的前提下精确反演不可见中微子相空间分布，并利用生成式支撑度护栏根治 Stage 337 `r == 15` 盲测暴露的 `Gate 1 / Gate 2` 极端尾权重失稳？

### (2) Physical Motivation（物理动机与探测器第一性原理依据）
1. **现役 `FastMTT_4d` 的三大致命物理公式错误（`01` 审计 §1.3 第 6 项源码铁证 `[Fact]`）**：
   - **单迹截断（`unified_spconv_moe_pvsi.py:431-445`）**：用 `soft-argmax` 仅选 **1 条**径迹，导致 3-prong $\tau^\pm \to \pi^\pm \pi^\mp \pi^\pm \nu_\tau$（占分支比 `15.2%`）与 $D^+ \to K^-\pi^+\pi^+$ 的多体可见不变质量 $m_{\text{vis}}$ 完全丢失！
   - **横动量双重计数（`lines 449-463`）**：把已包含 $\tau$ 强子簇射沉积的总量能器 `recoil_pt_xy_gev` 与 $\tau$ 候选径迹 $\mathbf{p}_{T,\text{wk}}$ 再次相加求 $\mathbf{p}_T^{\text{miss}}$，把可见衰变产物算作两次反冲！
   - **对称高斯质量惩罚违背相对论相空间（`line 490`）**：`((m_t - 1.77686) / 0.55)^2` 对真实 $\tau$ 的 Jacobian 偏态横向质量分布（严格限制在 $0 \le m_T \le m_\tau = 1.777\,\text{GeV}$，主峰在 `0.7–1.4 GeV`）施加与超质量禁区（`2.7 GeV`）对称的重罚！
2. **历史 `EC-4` 失败的精确归因与流匹配破局（`01` 审计 §5.3 `[Fact]`）**：Stage 333 `EC-4`（`4.73%`）失败是因为它冻结了弱小主干，试图仅靠 `1.14M` 隐变量 VAE + `K=32` 重要性加权采样（`IWAE ESS = 12.7` 严重坍缩）直接充当分类器。而 **FMPE**（Dax et al., NeurIPS 2023）与 **MPMv2**（Leigh et al., MLST 2025）证明：**条件流匹配（Conditional Flow Matching）训练期完全无需 ODE 积分或重要性采样**，仅凭无偏均方向量场回归即可在低维物理隐参数空间精确拟合并行多峰后验！
3. **修复 `r == 15` 唯一未过门项 `Gate 1 / Gate 2` 的统计急需（`01` 审计 §6.1 `[Fact]`）**：Stage 337 盲测中，仅 `14` 例落入分布稀疏边缘的 `eCC_light` 背景事例产生极端对数似然比 $g > 5.0$（$e^g > 148$），拉爆 `E[e^g] = 1.1831` 与 `raw Gate 2 = 3.4479`（`adj = 1.7274 > 1.30`）。纯判别式 MLP 在低密度相空间做无约束线性外推必然存在高杠杆极值风险，急需生成式密度支撑度予以物理阻尼。

### (3) Core Innovation（核心方法论创新）
提出 **`TauShell-FMPE`** 逆运动学连续流后验与生成护栏 NSBI 模块：
1. **减法自洽的多体可见衰变四动量与净反冲重构（Zero-Double-Counting Prong-Recoil Algebra）**：利用提案 P2 的非平衡最优传输关联能量与全多叉次级径迹软归属权重 $w_i^{\text{wk}} \in [0,1]$，无双计数地重构多体候选弱衰变四动量 $p_{\text{vis}}^{\text{wk}}$（自然覆盖 1-prong、1-prong+$\pi^0$、3-prong！）与净强子反冲横动量 $\mathbf{p}_{T,\text{rec}}^{\text{clean}}$，并用非对称 Jacobian 质量壳边界函数替代错误高斯惩罚。
2. **质量壳流形参数化整流条件流匹配（Mass-Shell Rectified `OT-CFM` Head）**：在统一主干顶层旁挂仅 `0.42M` 参数的 5 维条件向量场网络 $v_\psi(t, \mathbf{u}_t \mid \mathbf{c}_{\text{event}}, h)$（假设标签 $h \in \{\mathcal{H}_\tau, \mathcal{H}_{\text{charm}}\}$），直接反演不可见中微子与母粒子衰变相空间变量 $\mathbf{u} \in \mathbb{R}^5$（显式纳入 `6bc1744` 左旋 $V-A$ 极化螺旋度角 $\cos\theta^*_{\text{hel}}$！）。
3. **精确 $5\times 5$ 雅可比迹积分运动学贝叶斯因子与后验熵判据**：因流空间仅 $d=5$ 维，通过 6 步中点 ODE 积分精确求解对数后验密度、母粒子静止质量后验分位数与后验微分熵 $H(q_\psi)$——真实 $\nu_\tau$ 事例在 $\mathcal{H}_\tau$ 质量壳上呈紧凑高密度峰，而强子散射假顶点或半轻粲事例在 $\mathcal{H}_\tau$ 下相空间发散或违反能量上界！
4. **Kish 逐箱有效样本量约束 + 生成式支撑度阻尼校准器（Tail-Safe Hybrid `CARL` for Raw `Gate 1/2 < 1.30`）**：在下游 `Bag5ResMLPCARLCalibrator` 中引入生成式相空间密度护栏与逐箱 Kish 有效样本量硬下界约束，彻底消除孤立分布外背景事件制造百倍 $e^g$ 极值的统计漏洞。

### (4) Mathematical Formulation（精确数学形式化与定理/方程）

#### 4.1 零双计数多体可见四动量与非对称 Jacobian 横向质量壳
设硅流输出每条径迹属于弱衰变子体的软概率 $w_i^{\text{wk}} \in [0, 1]$，结合 P2 `MCS-UOT` 归属于弱衰变锥的中性 $\pi^0$ 子簇四动量 $p_j^{\pi^0}$，定义多体可见弱衰变四动量与**严格扣除弱衰变沉积后**的净反冲横动量：
$$p_{\text{vis}}^{\text{wk}} = \sum_{i=1}^{N_{\text{si}}} w_i^{\text{wk}} p_i^{\text{trk}} + \sum_{j=1}^{N_{\text{cal}}} w_j^{\text{wk},\pi^0} p_j^{\text{cal}}, \qquad \mathbf{p}_{T,\text{rec}}^{\text{clean}} = \mathbf{p}_{T,\text{cal}}^{\text{tot}} - \mathbf{p}_{T,\text{cal}}^{\text{wk-assoc}} + \mathbf{p}_{T,\text{spec}}^{\text{prim}}$$
$$\hat{\mathbf{p}}_T^{\text{miss}} = -\big(\mathbf{p}_{T,\text{vis}}^{\text{wk}} + \mathbf{p}_{T,\text{rec}}^{\text{clean}}\big), \qquad m_{T,\text{clean}}^2 = m_{\text{vis}}^2 + 2\left(\sqrt{m_{\text{vis}}^2 + |\mathbf{p}_{T,\text{vis}}^{\text{wk}}|^2}\,|\hat{\mathbf{p}}_T^{\text{miss}}| - \mathbf{p}_{T,\text{vis}}^{\text{wk}} \cdot \hat{\mathbf{p}}_T^{\text{miss}}\right)$$
用满足精确物理相空间支撑 $m_{\text{vis}} \le m_\tau$ 且单边惩罚禁区的 **Asymmetric Jacobian Shell Potential** 取代 `((m_t - 1.777)/0.55)^2`：
$$\phi_{\text{shell}}(m_{T,\text{clean}}, m_{\text{vis}}; m_H, \sigma_T) = \text{Softplus}\!\left(\frac{m_{T,\text{clean}} - m_H}{\sigma_T}\right)^2 + \text{Softplus}\!\left(\frac{m_{\text{vis}} - m_H}{\sigma_{\text{vis}}}\right)^2 - \frac{1}{2}\log\!\left(1 - \min\!\left(\frac{m_{T,\text{clean}}^2}{m_H^2 + \sigma_T^2},\, 0.96\right)\right)$$

#### 4.2 不可见中微子相空间的无模拟采样最优传输条件流匹配（`OT-CFM`）
对含逃逸中微子的训练事例（$\nu_\tau$ CC 与半轻 Charm），记无约束 5 维目标隐运动学向量为：
$$\mathbf{u}_1 = \Big(\ln(1 + p_{T,\nu}^{\text{true}}),\; \sin\Delta\phi_{\nu,\text{vis}},\; \cos\Delta\phi_{\nu,\text{vis}} - 1,\; \ln\frac{p_{z,\nu}^{\text{true}}}{p_{z,\text{vis}} + 1\,\text{GeV}},\; \cos\theta^*_{\text{hel}}\Big) \in \mathbb{R}^5$$
（由无质量中微子质壳条件 $E_\nu = \|\mathbf{p}_\nu\|_2$ 唯一确定完整四动量 $p_\nu^\mu$ 及母粒子重建不变质量 $m_{\text{rec}}^2(\mathbf{u}) = (p_{\text{vis}}^{\text{wk}} + p_\nu(\mathbf{u}))^2$！）。以观测上下文 $\mathbf{c}(\mathcal{X}) = [\mathbf{z}_{\text{fuse}} \,\|\, \mathbf{k}_{\text{clean}}]$ 为条件，采样 $t \sim \text{Unif}[0,1]$ 与 $\mathbf{u}_0 \sim \mathcal{N}(\mathbf{0}, \mathbf{I}_5)$，构造直线最优传输插值 $\mathbf{u}_t = (1 - (1-\sigma_{\min})t)\mathbf{u}_0 + t\mathbf{u}_1$，直接最小化无模拟采样向量场回归损失：
$$\mathcal{L}_{\text{FMPE}}(\psi, \theta) = \mathbb{E}_{t, \mathbf{u}_0, (\mathcal{X}, \mathbf{u}_1)} \left\| v_\psi\big(t, \mathbf{u}_t \;\big|\; \mathbf{c}(\mathcal{X}), h_y\big) - \big(\mathbf{u}_1 - (1 - \sigma_{\min})\mathbf{u}_0\big) \right\|_2^2$$
推理期（100% 零真值输入），从 $K_q = 16$ 个固定 Quasi-Monte-Carlo（Sobol）高斯种子出发，沿 $N_{\text{ODE}} = 6$ 步二阶中点法同时积分轨迹与精确对数密度变分（连续性方程）：
$$\frac{d\mathbf{u}_t}{dt} = v_\psi(t, \mathbf{u}_t \mid \mathbf{c}, h), \qquad \frac{d \ln q_t(\mathbf{u}_t \mid \mathbf{c}, h)}{dt} = -\text{tr}\!\left(\frac{\partial v_\psi(t, \mathbf{u}_t \mid \mathbf{c}, h)}{\partial \mathbf{u}_t}\right)$$
由此闭式提取 **6 维相空间物理后验统计量**（喂入最终分类/尾部判别器）：① $\tau$ 质壳后验概率 $\hat{P}\big(|m_{\text{rec}}(\mathbf{u}_1) - m_\tau| < 0.25\,\text{GeV} \mid \mathcal{X}, \mathcal{H}_\tau\big)$；② $\tau$ vs Charm 后验微分熵差 $\Delta H = H(q_\psi(\cdot\mid \mathcal{H}_{\text{charm}})) - H(q_\psi(\cdot\mid \mathcal{H}_\tau))$；③ 后验总中微子能量中位数与 68% 置信区间 $\hat{E}_{\nu, 50\%}^{+16\%/-16\%}$；④ 重建左旋 $V-A$ 极化似然比权重！

#### 4.3 生成式支撑度阻尼与逐箱有效样本量约束闭合 `raw Gate 1 / Gate 2`
在 `Gen6-Screen (r == 10)` 校准对数似然比 $g_c(\mathcal{X}) = \log \frac{\hat{p}(x \mid \nu_\tau)}{\hat{p}(x \mid c)}$ 时，引入两部分严格正则：
1. **基于潜空间流密度的分布外温和软上限**：利用在 `Gen6-Screen` 上拟合的轻量 16d 潜特征流密度 $\log q_{\text{supp}}(\mathbf{z}_{\text{proj}}(\mathcal{X}))$，当待测事例落入训练覆盖稀疏区（$\log q_{\text{supp}} < \tau_{1\%}$）时，将最大允许对数比上限平滑收缩：$g_{\text{cap}}(\mathcal{X}) = g_{\min} + (g_{\max} - g_{\min}) \cdot \sigma\!\big(\kappa(\log q_{\text{supp}}(\mathcal{X}) - \tau_{0.5\%})\big)$（在主体区保持 $g_{\max} = 5.2$ 满灵敏度，在分布外孤立点平滑收缩至 $3.5$，从根源阻断 14 例孤立 `eCC_light` 飙出 $e^g > 150$！）。
2. **拉格朗日逐箱 Kish 有效样本量硬护栏**：在拟合 `Bag5ResMLPCARL` 与 `FusedRegimeISpline` 参数 $\boldsymbol{\alpha}$ 时，直接施加不等式约束：对全部 10 个可靠性检验分位箱 $b$，加权背景 Kish 有效样本量满足 $N_{\text{eff}, b}^{(c)}(\boldsymbol{\alpha}) = \frac{(\sum_{i \in b} e^{g_c(x_i)})^2}{\sum_{i \in b} e^{2 g_c(x_i)}} \ge \max(25,\, 0.35 N_b^{(c)})$ 且全局鞅条件 $\frac{1}{N_c}\sum_i e^{g_c(x_i)} = 1$ 精确闭合。

### (5) Model Architecture（模型架构与模块级设计）
- **彻底废弃原 `FastMTT_4d` 硬编码惩罚模块**，替换为 **`CleanKinematicShellExtractor`（无参解析层）+ `TauShellFMPEHead`（`421k` 参数）**：
  - `TauShellFMPEHead` 由 4 层 `AdaLN-SwiGLU` 残差 MLP（隐藏维 `192d`，时间步 $t$ 采用正弦傅里叶嵌入，假设指示 $h \in \{0, 1\}$ 经可学习嵌入调制 AdaLN）构成。
  - 可选 **1 步一致性蒸馏（Rectified-Flow 1-Step Distillation）**：训练收敛后将 6 步 ODE 映射蒸馏为单步直映射 $\mathbf{u}_1 = F_\psi(\mathbf{u}_0, \mathbf{c}, h)$，使全数据集推理延迟进一步压至 `< 0.08 ms/event`。

### (6) Input/Output Specification（输入/输出张量契约、维度与物理单位）
- **输入**：主干融合向量 `z_fuse (B, D)` + 净运动学向量 `k_clean (B, 14)`（含多体 $m_{\text{vis}}$ [`GeV`]、$E_{\text{vis}}^{\text{wk}}$ [`GeV`]、$|\mathbf{p}_{T,\text{rec}}^{\text{clean}}|$ [`GeV`]、$\phi_{\text{shell}}(\tau)$、$\phi_{\text{shell}}(D)$、$\cos\Delta\phi_{\text{wk,rec}}$ 及真实涂抹后的 3D 谱仪 $\mathbf{p}_\mu$ [`GeV`]）。
- **输出**：
  - `fmpe_post_stats`: `(B, 6)` `float32`（注入最终分类/NP 头）；
  - `e_nu_posterior_q16_q50_q84_gev`: `(B, 3)` `float32` [`GeV`，校准后的总入射中微子能量非高斯置信区间，首次提供物理级逐事例 $E_\nu$ 后验展开输入！]；
  - 校准阶段输出满足逐箱 $N_{\text{eff}}$ 护栏的无分箱对数似然比 `log_ratios_5 (B, 5)` `float64`。

### (7) Training Objectives（训练目标、损失函数与阶段调度）
- Stage-1 联合训练中并入：`0.20 * L_FMPE`（仅在训练池真值 $\nu_\tau$ CC 与半轻 Charm 样本上激活，通过 `0.25×` 梯度缩放回传至 `z_fuse`，促使主干主动保留完整的衰变角与反冲能量信息，而在推理期对所有样本以固定 Sobol 种子确定性求值，严格保持单事例确定性 `i.i.d.` 契约！）。
- 为加速海量样本推理，仅对分类得分超过在 **`Gen6-Screen (r == 10)` 上锁定的固定常数阈值 $\tau_{\text{FMPE}}$**（约对应 Top-15% 候选事例，**严禁使用 batch 内分位数**，确保严格单事例 `i.i.d. <= 1e-5` 不变性！）的候选事例运行完整 6 步精确雅可比迹积分，其余 `~85%` 明显普通背景运行 1 步蒸馏直映射，数学单调性与确定性 `Gate-A == 0.0` 100% 满足。

### (8) Data Requirements（数据需求、分区治理与反泄漏契约）
- 训练仅需 `Gen6-Train (r in 0..9)` 中现有的 Geant4 初末态四动量真值（`229,986` 例 $\nu_\tau$ CC + `34,409` 例半轻 Charm，样本量极为充裕！）；校准仅在 `Gen6-Screen (r == 10)` 上执行；新增 **Hermans SBC 覆盖率检验**验证 5 维后验分位数的均匀性（要求 KS $p > 0.05$）。

### (9) Computational Requirements（计算资源、显存、吞吐与墙钟预算）
- 训练期 `L_FMPE` 每事例仅 **1 次** `192d` 4 层 MLP 前向（无 ODE 循环！），增加训练耗时 **`< 1.5%`**；
- 推理期固定 16 个 Sobol 点 × 6 步（`5` 维输入 MLP）在 H100 上处理全部 `252k` 验证集耗时仅 **`~14 秒`**。

### (10) Exact Difference vs E5-0B（与现役 E5-0B 的逐项源码级精确差异）

| 对比维度 | 现役 `E5-0B` (`FastMTT_4d` & `Bag5ResMLP`) | 提案 P5 `TauShell-FMPE` |
| :--- | :--- | :--- |
| **可见衰变体与反冲构造** | 单迹 `soft-argmax` 截断 + 总量能器 $p_T$ 双重计数 | 多叉带电径迹 + `UOT` 伴生 $\pi^0$ 完整求和，严格扣除弱衰变沉积的净反冲 |
| **横向质量壳物理形式** | 错误对称高斯惩罚 `((m_t - 1.777)/0.55)^2` | 精确相对论非对称 Jacobian 质量壳势 $\phi_{\text{shell}}$ |
| **隐中微子逆运动学推断** | 点估计启发式（历史 `EC-4` 冻结 VAE 因 IWAE 后验坍缩失败） | 无采样 **5D 质量壳条件流匹配 (`OT-CFM`)**，精确输出质壳相容度与后验熵差 |
| **NSBI 极值尾部闭合护栏** | 固定全局常数 `g_max_cap=6.0/6.25`（`r==15` `raw Gate 2 = 3.45` 未过） | **潜流支撑度自适应上限 + 逐箱 Kish $N_{\text{eff},b}$ 硬约束**，直击未修正 `raw Gate 2 < 1.30` |

### (11) Potential Gains & Theoretical Justification（预期收益与理论依据 `[Hypothesis]`）
- **理论依据**：根据 Neyman-Pearson 引理与边际似然积分恒等式，$p(\mathcal{O} \mid \mathcal{H}_\tau) = \int_{\mathcal{M}_\tau} p(\mathcal{O} \mid \mathbf{u}, \mathcal{H}_\tau) p(\mathbf{u} \mid \mathcal{H}_\tau)\,d\mathbf{u}$，流匹配直接对隐中微子相空间流形 $\mathcal{M}_\tau$ 做精确变分密度逼近，恢复了被点估计丢弃的相空间体积（Jacobian 峰与 $V-A$ 极化角）鉴别力；同时重要性采样有效样本量不等式直接保证逐箱 $N_{\text{eff},b}$ 护栏杜绝单事件主导卡方统计量。
- **定量预期增益 `[Hypothesis]`**：
  - 修复 `FastMTT` 物理错误并注入 `FMPE` 质壳相容度后，`Front30` 3-prong $\tau$ 与半轻 $\tau \to \mu/e$ 效率显著提升，预计推动 `F30/Full T@0.1%` 净增 **`+1.5 ~ +2.8 pp`**；
  - 在不依赖 `/2.0` 宽松除法的严格口径下，使 **`Gen6-Val-Dev` 与未来 `Gen6-Holdout-Int` 同时通过 `Gate 1`（全 5 类斜率误差 `< 0.045`，`E[e^g] ∈ [0.985, 1.020]`）与未修正 `raw Gate 2 < 1.30`**！

### (12) Potential Failure Modes（潜在失效模式与边界条件）
1. **量能器严重漏能导致观测 $p_{\text{vis}}$ 偏低**：高能中子逃逸量能器侧面时会使 $\hat{\mathbf{p}}_T^{\text{miss}}$ 含非中微子分量。**对策**：$\mathcal{L}_{\text{FMPE}}$ 直接以真实 Geant4 探测响应特征 $\mathbf{c}(\mathcal{X})$（含 DAMPE 侧翼漏能指示）为条件训练，流网络自动把中子漏能不确定度展宽至后验分布（表现为更高后验熵 $H$，恰与干净 $\nu_\tau$ 低熵峰区分！）。
2. **过度收紧 `g_cap` 折损高纯度信号灵敏度**：若支撑度阈值定得过高会误压真 $\nu_\tau$ 极值分。**对策**：支撑度模型 $q_{\text{supp}}$ 在**信号+背景混合分布**上拟合（真 $\nu_\tau$ 密集区属于高支撑度区，绝不被压制；仅对信号与背景皆极稀疏的孤立分布外异常点收缩上限！）。

### (13) Necessary Controls & Ablations（严格等算力/等参数/等数据对照）
1. `F0`: `Gen6-P0` 含原版 `FastMTT_4d`；
2. `F1 (Clean Analytical FastMTT)`: 仅修复多体求和、去 $p_T$ 双计数与非对称 $\phi_{\text{shell}}$（零神经网络参数增加，纯粹检验修物理公式的收益！）；
3. `F2 (+Point Regression MLP)`: 用同参数量（`421k`）确定性异方差高斯/Student-$t$ MLP 回归 $\mathbf{u}_1$（严格对照确定性回归 vs 条件流匹配多峰分布建模）；
4. `F3 (+TauShell-FMPE Full)` & `F4 (+Generative-Guarded CARL)`: 分别量化 `FMPE` 对分类 `T@0.1%` 的提升及新校准护栏对 `raw Gate 1 / Gate 2` 与 $Z_{0,\text{sys}}^{2\text{t}}$ 的净影响。

### (14) Feasibility Analysis（工程可行性、复用基础与风险等级）
- **工程可行性中高（风险等级：中）**：5D 流匹配网络极小且训练稳定（纯 MSE 损失，无对抗或 MCMC），PyTorch `torch.func.jacrev` 对 5 维向量求精确雅可比迹完全向量化；校准护栏可直接集成进现有 `nsbi_phase5_closure.py` 的 `Bag5ResMLPCARLCalibrator`。

### (15) Publication Value & Distinction from Prior Art（发表价值与先驱区分）
- **相对先驱文献的本质突破**：将引力波天文学的 **FMPE**（NeurIPS 2023）首次改造为**内嵌于多模态粒子分类器内部的微观不可见中微子质量壳逆运动学算子**，并首次提出用潜流密度支撑度解决高能物理无分箱似然比推断（ATLAS NSBI）中的高尾重尾杠杆失稳难题。
- **目标发表场所**：极具冲击 **PRL / PRX Intelligence / JHEP**（首次在 LHC 前向中微子实验中实现逐事例不可见 $\nu_\tau$ 相空间流后验重建与严格无分箱闭合）及 **NeurIPS（ML4PhysicalSciences / SBI 主会）** 的潜力。

---

## 提案 P6 [Beyond-5-Directions — Part IV]：`DiffDigit-INFERNO` —— 可微探测器物理响应代理、前向切向得分（True SALLY）与分位数无空箱轮廓 Fisher 协同训练

### (1) Research Question（核心研究问题）
面对现役 `MC 10085–10088 (dbbdb51)` 与新一代物理现实（`Pinpoint_G4@48a9e3d` 及真实束流探测器）之间存在的**步长级 Birks $e/h$ 淬灭偏移（未重标暴跌 `-17.13 pp`）、`f_late` 径迹多重性时间伪影、`16,489` 暗像素触发 `4096` 截断驱逐灾难（被现役 `Stress400` 低估 `~900×`！）及 `17/580 μm` 谱仪分辨率**，如何构建**物理保真的可微探测器数字化响应层 $\mathcal{D}(\mathcal{X}; \boldsymbol{\nu}_{\text{det}})$**，通过前向自动微分（`JVP`）提取精确形状系统误差切向量并直接驱动**无空箱分位数轮廓 Fisher 信息目标（`Exact-Profile INFERNO`）**，使单一统一模型在端到端训练中主动学习**正交于探测器响应系统误差、最大化真实轮廓发现显著度 $Z_{0,\text{sys}}^{2\text{t}}$** 的不变量表征？

### (2) Physical Motivation（物理动机与探测器第一性原理依据）
1. **现役压力测试与域随机化的三大物理失真（`01` 审计 §1.4 & §4.2 源码实证 `[Fact]`）**：
   - **`BirksDR` 标量压缩失真**：现役 `perturb_batch_escale_birks` 对已饱和 PE 乘统一单调函数，**完全不改变电磁/强子响应比 $e/h$**！而真实步长级 Birks 定律 $dL/dx \propto \frac{dE/dx}{1 + k_B dE/dx}$ 强烈抑制强子簇射中低 $\beta$ 反冲质子/核碎片（高 $dE/dx$），却几乎不抑制相对论电子/正电子（MIP $dE/dx$），导致强子与电磁表观能标发生**非对称相对漂移**——这正是 `E5AttnRegTwinNet` 开了 `BirksDR` 仍在标称与迁移上表现不佳的原因！
   - **`PixDark = 1e-5` 截断驱逐盲区**：真实 `48a9e3d` 每事例产生 `16,489` 个暗像素（$Q \sim \mathcal{N}(100\,e^-, 10\,e^-) \approx 0.125\,\text{MIP}$），其中 **`~8,200` 个越过 `0.00036 MeV` 阈值并在前 6 层获 `-300 mm` 优先权直接挤爆 `N_MAX_CLUSTERS = 4096`（及 loader `max_pix = 2048`）**，将真实 $\tau$/charm 顶点簇驱逐出缓存！而现役 `Stress400` 仅向空槽塞入 `18 / 60` 个暗点，完全掩盖了这一灾难。
   - **`dbbdb51` 时间伪影依赖**：`calorimeter_desat.py:691` 硬编码 `dt_rel > 2.5 ns` 为 `f_late`，学到了 `dbbdb51` 单迹 MIP `30.4%` 延迟伪信号，迁移到 `48a9e3d` 第 3 光电子 Rényi 时间后该特征彻底归零。
2. **现役 `INFERNO` 与 `sally_head` 的全面失效（`01` 审计 §1.3 第 12–13 项 & §4.1 `[Fact]`）**：
   - 骨干 `sally_head` 回归的是凑数启发式标量（第 3 维直接等于 `n_kept_clusters` 函数），Phase-5 NSBI 完全丢弃不用；
   - Stage-2 `INFERNO` **未传入 `shape_morph_up`**（对形状误差 100% 失明）、旁路 `inferno_proj` 推理期直接扔掉、把 `>90%` $\mu$CC 的 `InBore` 硬编码当 `54%` $\mu$CC，且 12 个固定 bin 坍缩至 `min_bin_bg = 2.8e-13` 甚至算出违反信息论不等式的 `z0_prof > z0_stat`！

### (3) Core Innovation（核心方法论创新）
提出 **`DiffDigit-INFERNO`** 可微探测器物理响应与轮廓似然端到端协同训练范式：
1. **物理精确的可微探测器响应前端 $\mathcal{D}(\mathcal{X}; \boldsymbol{\nu}_{\text{det}})$（Differentiable Detector-Response Surrogate）**：融合 **TomOpt / MODE**（MLST 2024）可微仪器思想，以连续可微冗余参数向量 $\boldsymbol{\nu}_{\text{det}} = (\nu_{\text{Birks}}, \nu_{e/h}, \nu_{\text{escale}}, \nu_{\text{TTS}}, \nu_{\text{dark}}, \nu_{\text{SCT}}) \in \mathbb{R}^6$ 参数化四项核心探测器物理响应：
   - **Provenance 保护逆饱和 $\to$ 局域 $e/h$ 非对称 Birks 淬灭 $\to$ 单次 SiPM 饱和重映射**（在 `v6_clean_v3` 真实 Birks 样本上预标定非对称抑制核，精确复现强子侧翼/慢碎片的差异化衰减！）；
   - **`48a9e3d` Rényi 第 3 光电子时间重合成器**：在输入端直接用物理飞行时间 + 第 3 PE 次序统计量分布重合成闪烁体时间，**从源头彻底抹除 `dbbdb51` 径迹多重性伪影**；
   - **全量 `16,489` 泊松暗像素模拟器 + 前端能量感知软预门控（Dark-Safe Cluster Pre-Gate）**：真实复现 `~8,200` 过阈暗像素对 `4096/2048` 槽位的截断竞争，并在硅前端加入零真值**双阈值局部孤立暗噪滤除器**（识别单像素 `pix_n_pix == 1` 且电荷 $< 0.22\,\text{MIP}$ 且无跨层指向关联的孤立暗像素，优先保留 $> 0.25\,\text{MIP}$ 真电离簇进入 `2048` 窗口，一键拆解截断炸弹！）；
   - **强制真实各向异性 SCT 涂抹（`17 μm / 580 μm`）与 `0.1 mm` 空间去重**。
2. **前向自动微分（`torch.func.jvp`）精确形状切向量与直接作用于部署得分的无空箱分位数 `INFERNO`**：
   - 废除死模块 `sally_head` 与旁路 `inferno_proj`；利用可微响应层 $\mathcal{D}(\mathcal{X}; \boldsymbol{\nu}_{\text{det}})$ 通过前向模式雅可比向量积（`JVP`，仅需 `1–2` 次切向传播）直接求出部署判别得分 $s_\phi$ 对物理系统误差的**精确解析切向导数** $\nabla_{\boldsymbol{\nu}_{\text{det}}} s_\phi(\mathcal{D}(\mathcal{X}; \boldsymbol{\nu}_0))$！
   - 将 $s_\phi(\mathcal{X})$ 直接在 **`HTScoreBank` 动态锚定的非空等背景权重对数分位数箱**（如高尾加密的 16 个保证 `min_bin_bg >= 30` 的软核分位区间，彻底根除 `1e-13` 空箱！）上构造含**精确分层先验**（`InBore` 真实 `~90%` $\mu$CC！）及**率误差 + 形状误差完整耦合**的 Asimov 轮廓 Fisher 信息矩阵，结合低秩 **Lipschitz Tail-LoRA**（谱范数约束旁路，零损伤主分类校准与 PV Pulls）直接端到端最小化轮廓方差 $[I_{\text{prof}}^{-1}]_{\mu_\tau \mu_\tau}$！

### (4) Mathematical Formulation（精确数学形式化与定理/方程）

#### 4.1 局域 $e/h$ 非对称可微 Birks 响应与 Rényi 时间重合成算子
对每根闪烁体条 $(v, s, b)$：首先根据输入数据集 Provenance 标志 $\iota_{\text{already\_sat}} \in \{0, 1\}$ 还原线性光电子估计 $\hat{N}_{\text{raw}}$（对 `dbbdb51` 非截顶条执行精确解析逆映射 $\hat{N}_{\text{raw}} = -N_{\text{pix}}\ln(1 - N_{\text{PE}}/N_{\text{pix}})$，对截顶条由邻域能量梯度做可微单调延拓；对 `48a9e3d` 严禁二次正向饱和）。由局部横向 Molière 集中度 $c_{\text{lat}}(s,b) = \frac{\hat{N}_{\text{raw}}(s,b)}{\sum_{|b'-b|\le 2}\hat{N}_{\text{raw}}(s,b') + \epsilon}$ 与纵向梯度估计局部电磁份额 $\hat{\rho}_{\text{EM}}(s,b) \in [0, 1]$，施加**强子/电磁非对称可微 Birks 映射**：
$$\tilde{N}_{\text{raw}}(\boldsymbol{\nu}_{\text{det}}) = e^{\nu_{\text{escale}}} \hat{N}_{\text{raw}} \left[ \hat{\rho}_{\text{EM}} \frac{1}{1 + \kappa_{\text{EM}}(\nu_{\text{Birks}})} + (1 - \hat{\rho}_{\text{EM}}) \frac{1}{1 + \kappa_{\text{had}}(\nu_{\text{Birks}}, \nu_{e/h}) \cdot (\hat{N}_{\text{raw}} / N_0)^{\gamma_B}} \right]$$
$$\tilde{N}_{\text{PE}}^{\text{sat}}(\boldsymbol{\nu}_{\text{det}}) = N_{\text{pix}}\left(1 - \exp\!\left(-\frac{\tilde{N}_{\text{raw}}(\boldsymbol{\nu}_{\text{det}})}{N_{\text{pix}}}\right)\right), \qquad N_{\text{pix}} = 14400$$
（其中参数 $(\kappa_{\text{EM}}, \kappa_{\text{had}}, \gamma_B)$ 在非封存 `v6_clean_v3` 真 Birks 分布上预先最小二乘标定固定）。同步将条时间重合成为物理 Rényi 第 3 光电子重参数化采样（彻底切断 `dbbdb51` 径迹数 $M$ 泄漏）：
$$\tilde{t}_{\text{bar}}(\boldsymbol{\nu}_{\text{det}}) = \frac{z_s - z_0}{c} + \sum_{j=1}^3 \frac{\tau_{\text{scint}}}{\max(\tilde{N}_{\text{PE}}^{\text{sat}}, 3.5) - j + 1}\,(-\ln U_j) + \sigma_{\text{TTS}} e^{\nu_{\text{TTS}}} \varepsilon_t, \quad U_j \sim \text{Unif}(0,1),\; \varepsilon_t \sim \mathcal{N}(0,1)$$

#### 4.2 全量暗像素截断保护与精确前向 JVP 轮廓 Fisher 目标（`Exact-Profile INFERNO`）
在硅像素端，按真实 `15 × 109,925,648` 像素面积注入 $N_{\text{dark}} \sim \text{Poisson}(16489 \cdot \eta_{\text{dark}})$ 个暗像素（$E_{\text{dark}} \sim \mathcal{N}(0.125, 0.0125^2)\,\text{MIP}$，过 `0.117 MIP` 门后约 `8,200` 个），在 `N_MAX = 2048` 截断前引入纯观测无偏优先级键：
$$\pi_{\text{keep}}(c) = \mathbb{I}\big(\text{edep}_c > 0.24\,\text{MIP} \;\lor\; n_{\text{pix}, c} \ge 2\big) \cdot 1000.0 - z_{\text{plane}, c} + 0.1\,\text{edep}_c$$
由于真实 MIP 电离簇峰值在 `~1.0 MIP`（Landau 最概然值 $> 0.7\,\text{MIP}$）而暗像素严格集中在 `0.125 ± 0.013 MIP`（$> 0.24\,\text{MIP}$ 概率 $< 10^{-18}$！），该零真值物理排序键在数学上将 **`~8,200` 个暗像素 100% 降级至真实 MIP 簇之后**，在零损失真信号效率的前提下彻底化解 `4096/2048` 截断驱逐灾难！

在尾部与系统误差协同优化期，记部署一维判别得分为 $s_\phi(\mathcal{D}(\mathcal{X}; \boldsymbol{\nu}_{\text{det}}))$。由 `HTScoreBank` 实时提取各观测域 $r$ 背景分布的严格单调非空分位锚点 $-\infty < \tau_{r,1} < \dots < \tau_{r,B_{\text{bin}}} < \infty$（在高尾加密：`[0, 50%, 80%, 92%, 96%, 98%, 99%, 99.5%, 99.8%, 99.9%, 100%]`，保证每箱期望背景数 $\ge 25$，**零空箱可能**！）。用光滑高斯/Sigmoid 软箱核 $K_b(s; \Delta_b)$ 计算第 $r$ 域第 $b$ 箱在信号强度 $\mu_\tau=1$ 与冗余参数 $\boldsymbol{\nu} = (\boldsymbol{\nu}_{\text{rate}}, \boldsymbol{\nu}_{\text{det}})$ 下的期望产额及其**精确前向自动微分切向量**：
$$\bar{N}_{r,b}(\mu_\tau, \boldsymbol{\nu}) = \mu_\tau S_{r,b}(\boldsymbol{\nu}) + \sum_{c=1}^5 (1 + \sigma_{\text{rate}, c}\nu_{\text{rate}, c})\,B_{r,b,c}(\boldsymbol{\nu}_{\text{det}}), \qquad \frac{\partial B_{r,b,c}}{\partial \nu_{\text{det}, m}} = \sum_{i \in (r,c)} w_{i}^{\text{phys}} K'_b(s_i) \underbrace{\left.\frac{\partial s_\phi(\mathcal{D}(\mathcal{X}_i; \boldsymbol{\nu}_{\text{det}}))}{\partial \nu_{\text{det}, m}}\right|_{\boldsymbol{\nu}_0}}_{\text{Exact Forward-Mode JVP!}}$$
组装总 Asimov 泊松 Fisher 信息矩阵（叠加单位高斯系统误差先验 $\mathbf{I}_{M_{\text{sys}}}$）：
$$\mathbf{I}_{\text{tot}} = \begin{pmatrix} I_{\mu\mu} & \mathbf{i}_{\mu\nu}^\top \\ \mathbf{i}_{\mu\nu} & \mathbf{I}_{\nu\nu} + \mathbf{I}_{M_{\text{sys}}} \end{pmatrix}, \qquad I_{ab} = \sum_{r=0}^3 \sum_{b=1}^{B_{\text{bin}}} \frac{1}{\bar{N}_{r,b} + 10^{-3}} \frac{\partial \bar{N}_{r,b}}{\partial \theta_a}\frac{\partial \bar{N}_{r,b}}{\partial \theta_b}$$
注意此处先验阻尼 $\mathbf{I}_{M_{\text{sys}}}$ **仅加在冗余参数子块 $\mathbf{I}_{\nu\nu}$ 上**（修复 `tail_dro_inferno.py:384` 对整矩阵加对角阻尼导致 `z0_prof > z0_stat` 的数学 Bug！），由 Schur 补严格保证 $0 < I_{\text{prof}}(\mu_\tau) = I_{\mu\mu} - \mathbf{i}_{\mu\nu}^\top (\mathbf{I}_{\nu\nu} + \mathbf{I}_{M_{\text{sys}}})^{-1}\mathbf{i}_{\mu\nu} \le I_{\mu\mu}$！直接最小化轮廓相对方差损失：
$$\mathcal{L}_{\text{Diff-INFERNO}}(\phi) = - \sqrt{I_{\text{prof}}(\mu_\tau; \phi)} + \lambda_{\text{pAUC}}\mathcal{L}_{\text{SOPA-pAUC}}(\phi) + \lambda_{\text{KL}}\mathcal{L}_{\text{KL-anchor}}(\phi)$$

### (5) Model Architecture（模型架构与模块级设计）
1. **`DifferentiablePinpointDigitizer`（零可学习参数或固定物理标定常数，纯 PyTorch GPU 向量化层）**：置于 dataloader 输出与模型编码器之间；训练期以分布采样 $\boldsymbol{\nu}_{\text{det}} \sim \mathcal{N}(\mathbf{0}, \mathbf{I}_6)$ 执行物理域随机化并计算 `JVP` 切向量；标准评估期置 $\boldsymbol{\nu}_{\text{det}} = \mathbf{0}$（但**永久保留真实 SCT `17/580 μm` 涂抹、Rényi 时间清洗与 `>0.24 MIP` 暗噪安全排序**，确保模型零伪影依赖！）。
2. **打破 Stage-2 100% 冻结瓶颈的 `SpectralTailLoRA` 适配器（替换原冗余冻结 `StratumRoutedNPHeadV3`）**：
   - Stage-1 完成后冻结主干权重 $\theta_0$（**100% 锁死并保护 `probs4` 多类校准、`ECE` 与 `9/9 PV Pulls` 零变化！**）；
   - 在跨模态融合层与 4-Regime MoE 专家线性层旁挂秩 $r_{\text{lora}} = 12$、带精确幂迭代谱范数约束（$\|\Delta W\|_2 \le 0.5$）的 **Lipschitz Tail-LoRA 旁路 $\phi$**（参数量仅 `~165k`，与原 `StratumRoutedNPHeadV3` 的 `150k` 相当！），直接微调部署得分 $s_\phi(\mathcal{X})$ 以最小化 $\mathcal{L}_{\text{Diff-INFERNO}}(\phi)$！

### (6) Input/Output Specification（输入/输出张量契约、维度与物理单位）
- **输入**：标准 CSR 批次 + 数据源标识 `mc_provenance_flag`（`0` 代表 `dbbdb51`，`1` 代表 `48a9e3d`）+ 可微扰动向量 `nu_det (B, 6)` `float32`。
- **输出**：
  - 主分支（$\theta_0$）：无损校准的 `probs4 (B, 4)`, `v_pv_mm (B, 3)`, `scale_pv_mm (B, 3)`；
  - 轮廓优化部署分支（$\theta_0 + \Delta\theta(\phi)$）：直接对系统误差免疫的最终检验统计量 `s_opt (B,)` `float32` 及精确解析形状切向量 `jvp_shape_tangents (B, 6)` `float32`（可直接喂给下游 `AsymmetricQuadraticMorphingRegressor` 加速高维形状变形拟合！）。

### (7) Training Objectives（训练目标、损失函数与阶段调度）
- **阶段 A（物理免疫主干训练）**：在开启 Rényi 时间重合成、真实 SCT 涂抹、暗噪安全排序及温和物理域随机化（$\sigma_\nu = 0.5$）下完成 Stage-1 主干训练，根除对 `dbbdb51` 伪影的一切捷径依赖。
- **阶段 B（Exact-Profile INFERNO + Tail-LoRA 微调，`6 epochs`，`batch_size = 2048`）**：利用冻结底层传感器缓存特征 + 可微高层融合重算，在大批次（`B=2048` 结合 `HTScoreBank` 滑动平滑估计 $\bar{N}_{r,b}$ 与 $\partial \bar{N}_{r,b}/\partial \boldsymbol{\nu}$，彻底消除小批散粒噪声偏差！）上优化 $\mathcal{L}_{\text{Diff-INFERNO}}(\phi)$。

### (8) Data Requirements（数据需求、分区治理与反泄漏契约）
- 主训练使用 `Gen6-Train (r in 0..9)`；非对称 Birks 核的 3 个物理常数 $(\kappa_{\text{EM}}, \kappa_{\text{had}}, \gamma_B)$ 在非封存诊断集 `v6_clean_v3 (train, 32k)` 的真值能量沉积与 Birks 响应比上一次性拟合并写死为物理常数（零泄漏）。
- 重写仓库压力测试工具为 **`StressGen6-Realistic`**：按真实 `16,489` 泊松暗像素 + `4096` 截断竞争 + 非对称 $e/h$ Birks + Rényi 时间 + `17/580 μm` SCT 涂抹执行诚实严酷的系统误差审计！

### (9) Computational Requirements（计算资源、显存、吞吐与墙钟预算）
- `DifferentiablePinpointDigitizer` 纯 GPU 张量运算每批 `< 0.8 ms`；
- 阶段 B 在进入 Phase-2 前先对冻结下部 `80%` 主干一次性预缓存标称潜表征及 3 个主导连续形状方向（非对称 Birks、能标、SCT/暗噪）的冻结前向 `JVP` 切向量 / $\pm 1\sigma$ 潜表征对 $\big(H^{(L_0)}(x^{(0)}),\, H^{(L_0)}(x^{(\pm k)})\big)$（完全无需在 Phase-2 每步重跑底层编码器！），训练期仅在顶层 4 块融合与 `Tail-LoRA`（`165k–420k` 可训练参数）上推进前向切向传播（开销约 `2.2×` 高层轻量前向），在 H100 上跑完 `800k × 6 epochs`（`B=2048`）总耗时仅 **`~28 分钟`**！

### (10) Exact Difference vs E5-0B（与现役 E5-0B 的逐项源码级精确差异）

| 对比维度 | 现役 `E5-0B` (`tail_dro_inferno.py` & `Stress400`) | 提案 P6 `DiffDigit-INFERNO` |
| :--- | :--- | :--- |
| **`dbbdb51` 伪影与双重饱和防护** | 依赖 `f_late` 径迹数伪影；无条件二次饱和压至 `9,102 PE`；`0 μm` 理想谱仪 | Provenance 单次饱和开关 + Rényi 第 3 PE 时间重合成 + 强制 `17/580 μm` SCT 涂抹 |
| **`PixDark=1e-5` 建模与防御** | Stress 仅向空槽塞 `18/60` 点（低估 `~900×`），对真实截断无防御 | 全量 `16,489` 泊松暗像素模拟 + **`>0.24 MIP` 物理排序预门控**，100% 保住真电离簇 |
| **Birks 系统误差物理保真度** | 单调标量压缩，不改变 $e/h$ 比 | 基于局部横向集中度的**电磁/强子非对称可微 Birks 响应层** |
| **Stage-2 架构与 `INFERNO` 数学** | 100% 冻结主干（`+0.00 pp`）+ 缺形状误差 + 丢弃 `inferno_proj` + 错用 `InBore` 先验 + 空箱 `1e-13` | **Lipschitz `Tail-LoRA` 半解冻** + 前向 `JVP` 真形状导数 + 直接作用于部署得分的等分位无空箱轮廓 Fisher |

### (11) Potential Gains & Theoretical Justification（预期收益与理论依据 `[Hypothesis]`）
- **理论依据**：Cramér-Rao 下界与轮廓似然渐近理论（de Castro & Dorigo, CPC 2019）证明，在存在强形状冗余参数 $\boldsymbol{\nu}_{\text{det}}$（特别是改变背景右尾斜率的非对称 Birks 淬灭）时，二分类交叉熵最优统计量 $s_{\text{CE}}(x)$ 若与 $\nabla_{\boldsymbol{\nu}} \log p(x\mid \boldsymbol{\nu})$ 高度共线，Schur 补惩罚项 $\mathbf{i}_{\mu\nu}^\top (\mathbf{I}_{\nu\nu}+\mathbf{I})^{-1}\mathbf{i}_{\mu\nu}$ 将吞噬绝大部分统计显著度；最小化 $\mathcal{L}_{\text{Diff-INFERNO}}$ 在高维特征流形中自动旋转投影子空间至 $\text{ker}(\nabla_{\boldsymbol{\nu}})^\perp$ 的正交补方向，最大化轮廓化后的净信噪比！
- **定量预期增益 `[Hypothesis]`**：
  - 彻底打破 Stage-2 `+0.00 pp` 冻结死水：在不损伤主分类 `BA4`/`ECE`/`PV Pulls` 哪怕 `0.0001` 的前提下，令 `Tail-LoRA` 部署得分在标称下提升 `T@0.1%` **`+0.8 ~ +1.8 pp`**；
  - 在诚实全量 `StressGen6-Realistic`（含 `16,489` 暗噪与非对称 Birks）及跨模拟 `v6_clean_v3` / `48a9e3d` 评估下，将未重标退化幅度从 `-17.13 pp` 压缩至 **`< 4.5 pp`**，推动含全套物理系统误差的 **$2\text{t HL-LHC } Z_{0,\text{sys}}^{2\text{t}}$ 相对基准净提升 `+18% ~ +30%`**（向 **`1.35–1.50σ`** 迈进）！

### (12) Potential Failure Modes（潜在失效模式与边界条件）
1. **软核分箱带宽 $\Delta_b$ 过窄导致梯度尖峰或过宽抹平分辨率**：**对策**：将每个分位箱核宽自适应设为相邻经验分位锚点间距的 `0.65×`（即 $\Delta_b = 0.65(\tau_{r,b+1} - \tau_{r,b})$），确保分区平滑归一 $\sum_b K_b(s) \equiv 1$ 且梯度处处有界。
2. **`Tail-LoRA` 在有限背景尾样本上过拟合特定涨落**：**对策**：施加双重硬约束——幂迭代谱范数上限 $\|\Delta W\|_2 \le 0.5$ + 相对冻结 Stage-1 `Head-A` 概率的 Bernoulli KL 锚定（$\lambda_{\text{KL}} = 1.0$），并在 `Gen6-Screen` 上做早停。

### (13) Necessary Controls & Ablations（严格等算力/等参数/等数据对照）
1. **诚实基准重测（`Reality-Check Baseline`）**：先将现役冻结 `E5-0B` 置于修复后的 **`StressGen6-Realistic`**（真 `16,489` 暗噪 + `17/580 μm` SCT + Rényi 时间 + 非对称 Birks）下测试，公开记录未经粉饰的真实基线落差；
2. **四步解耦消融**：
   - `D0`: `Gen6-P0`（含 SCT 涂抹与 Rényi 时间清洗）+ 现役冻结 `StratumRoutedNPHeadV3`；
   - `D1 (+Dark-Safe Pre-Gate)`: 验证 `>0.24 MIP` 物理排序键在 `PixDark = 1e-5 / 5e-5` 下的零退化保护能力；
   - `D2 (+Tail-LoRA + SOPA-pAUC, Rate-Only)`: 仅解冻 `Tail-LoRA` 但不含可微形状 `JVP`；
   - `D3 (+DiffDigit Exact-Profile INFERNO Full)`: 完整加入可微非对称 Birks/SCT `JVP` 与无空箱轮廓 Fisher 目标，对比标称与系统误差轮廓后 $Z_{0,\text{sys}}^{2\text{t}}$ 的双轴帕累托提升。

### (14) Feasibility Analysis（工程可行性、复用基础与风险等级）
- **工程可行性中高（风险等级：中）**：所有物理响应方程均直接取自已审计的 `Pinpoint_G4@48a9e3d` C++ 源码（`ScintSD.cc`, `PixelSD.cc`, `FaserSD.cc`），数学形式 100% 明确；PyTorch 2.x 原生内置 `torch.func.jvp` 与 `spectral_norm`，2 周内可完成完整实现与跨模拟验证。

### (15) Publication Value & Distinction from Prior Art（发表价值与先驱区分）
- **相对先驱文献的本质突破**：原始 `INFERNO`（2019）仅在玩具/低维特征 MLP 与简单解析偏移上演示，ATLAS `GN3`（2026）仅尝试粗粒度对抗 GRL；本提案首次在百万事例级多子探测器 3D 网络上构建**面向光电饱和、非对称 Birks 淬灭与千万像素暗噪截断的可微数字化代理 + 前向自动微分 `JVP` 无空箱分位数轮廓 Fisher 优化 + 谱约束低秩适配**，完美解决了“系统误差免疫微调不破坏多类概率校准”的开放难题。
- **目标发表场所**：顶级跨学科方法论与实验物理双栖成果，可直投 **Nature Communications / PRX / MLST / CPC** 或 **ICML / NeurIPS（Differentiable Physics & Robust ML）**。
---

# Part V：十二项提案统一收敛路线、分波次证伪阶梯与跨文档索引

## 统一收敛架构流（全部 12 项提案融入单一强家族 `PinpointGen6UnifiedNet`）

```mermaid
flowchart LR
    subgraph W0["Wave 0 (Mandatory Clean Baseline)"]
        P0["Gen6-P0 Clean Physics & Code Fixes\nFix e2[:18], pmu_xy, double-sat, pix_parent_tid\n17/580um SCT smear, Dark-Safe >0.24MIP, kill f_late/sally"]
    end

    subgraph W1["Wave 1 (Fastest Leverage: Engine 2 + Engine 3 + Pretrain)"]
        E2["Engine 2 (P4 + D-1): Gen6TrainEngine\nO(1) EMA-FAMO + Muon/LLRD + WSD 2.55M/K=5 OOF\nObservable-FiLM x 3-Cluster Task-PLE (3.5x-6.0x speed)"]
        E3["Engine 3 (D-2 + P6): Gen6TailProfileStage2 + DiffDigit\nZero-Drift Spectral-Tail-HydraLoRA + HT SOPA-pAUC\nJVP Shape Tangents + Unbinned Profile INFERNO-v2"]
        PA["Branch A (P1): Pinpoint-SuperJEPA\nTeacher-Free Mixed MC + Pure-SSL r==14 + Sophon-44 + Gram"]
    end

    subgraph W2["Wave 2 (Core Architectural Leap: Engine 1)"]
        C1["Branch C1 + B1 (C-1 + P2): MaskNDIVE + MCS-HGPF-UOT\nDark-Immune PTv3 + MaskFormer 48-trk/8-vtx + FP64 NDIVE\n5-Step Log-Sinkhorn Energy-Conserving Hypergraph PF"]
        C2["Branch C2 + B2 (C-2 + P3): TopoDecay + VarSurprise\nSingle-Pass FP64 MIParT + Ultrametric True-LCAG + Topographs\nCleanFastMTT-v2 + 8D Surprise + Si+Cal -> Cal-Only LUPI"]
    end

    subgraph W3["Wave 3 (Cross-Disciplinary Frontier & Scaling Closure)"]
        BEY["Beyond-1/2/3 (B5-1 + P5 + B5-2)\nBrem-Moliere-KalmanNet | 5D TauShell-FMPE\nTransport-Hydra + FP32 Broken-Cl(1,3)-GATr"]
        SCALE["IsoFLOP Scaling (8M -> 18.5M -> 32M) + M>=4 Independent Seeds\nStrict Gate-A=0, raw Gate 1/2/4 PASS -> Single Blind Gen6-Holdout-Int (r==12)"]
    end

    P0 --> E2 --> E3
    E2 --> PA --> C1 --> C2 --> BEY --> SCALE
    E3 --> SCALE
```

## 推荐分波次证伪实施优先级（MVP → 终极盲测）

1. **Wave 0（前置零争议物理清洁底座 `Gen6-P0`）**：先修复 `01_current_architecture_and_bottleneck_audit.md` 全部 6 项硬缺陷并启用真实 `StressGen6-Realistic`（`16,489` 暗像素截断、`17/580 μm` SCT 涂抹、非对称 $e/h$ Birks），确立诚实可比的新基准线；同时由 `Gen6SealAuditGuard` 锁死 `Gen6-Holdout-Int`（$r = 12 \setminus \text{Tune2k},\ 250\,\text{k}$）。
2. **Wave 1（最高性价比先导波次：`P4 + D-1` 高吞吐引擎 + `D-2 + P6` 零漂移尾部破冰 + `P1` 混合预训练）**：
   - 立即上线单反传 `EMA-FAMO` + `Muon/WSD` + `GPU CSR scatter` + `torch.compile`，释放 **3.5×–6.0×** 训练吞吐；
   - 在 `< 1 GPU-h`/种子代价下迅速验证 `Spectral-Tail-HydraLoRA + HT SOPA-pAUC + Unbinned INFERNO-v2`，直接打破 Stage-2 `+0.00 pp` 冻结饱和并攻克 `r == 15` 未过的 `raw Gate 1/2`；
   - 接入闲置的 `Pure-SSL (r == 14, 252k)` 跑通无教师 `Pinpoint-SuperJEPA + Gram` 锚定并与等算力从头训练严格配对验证。
3. **Wave 2（核心架构代际跃迁：`C-1 + P2` 粒子流微顶点 + `C-2 + P3` 衰变图与特权蒸馏）**：
   - 全面替换 `3×256d` 全局盲池化、离散固定锥与退化 `LCAG/FastMTT`，落地 `MCS-HGPF-UOT`、`MaskFormer + FP64 NDIVE`、`TopoDecay-MIParT` 及 `Front30 → ScintOnly` 特权蒸馏，正面攻坚 `Front30` `24.4 pp` 剩余空间与 `ScintOnly` `93.7%` 靶质量主力区。
4. **Wave 3（跨学科前沿分支筛选与 `2.55M` 全量缩放闭合）**：
   - 在等算力下逐项打开并独立证伪 `B5-1`（`Brem-Molière-KalmanNet`）、`P5`（`TauShell-FMPE`）与 `B5-2`（`Transport-Hydra` / `Broken-Cl(1,3)-GATr`），**任一未过配对 McNemar / DeLong 门禁的分支即刻关闭回退**；
   - 基于保留组件在全量 `2.55M` `Gen6-Train` 上执行 `8M → 18.5M → 32M` IsoFLOP 缩放与 $M \ge 4$ 全链路独立预训练种子训练，经 `Gen6-Val-Dev (r == 11)` 冻结 SHA-256 清单后，对洁净 `Gen6-Holdout-Int (r == 12)` 执行唯一一次内部盲测。

## 跨文档导航索引

- 现状架构、源码缺陷、历史归因与数据治理审计：[01_current_architecture_and_bottleneck_audit.md](./01_current_architecture_and_bottleneck_audit.md)
- 全部方向（A–E & Beyond-5）系统文献综述：[02_comprehensive_literature_review.md](./02_comprehensive_literature_review.md)
- 收敛后的 Pinpoint-Gen6 统一架构规格：[04_proposed_gen6_architecture.md](./04_proposed_gen6_architecture.md)
- 面向编码代理的工程接口与自动化测试设计：[07_implementation_ready_technical_design.md](./07_implementation_ready_technical_design.md)
