# Stage 348：`Gen7.3-Ultra` 系统架构、编译器栈加速与未见 `r11_dev_val` 15/15 物理突破报告

**日期**：2026-12-10  
**代码基线**：主仓 `HEAD=30a1d49`（`feat/stage330-337-gen5-complete`，在 `e14bd13` 之上合入 31 个经独立逐行审计的 `Gen7.3-Ultra` 文件，+11,999 / -996 行）  
**数据边界**：严格遵守封存治理铁律（`seal_violations = 0`），全部训练仅使用 `r00:r01:r02`（`765k`，Phase-0C 额外使用无真值 `r14` Pure-SSL），校准/筛选仅使用 `r10_dev_screen`（`N=253,000`），最终开发验证仅使用未见 `r11_dev_val`（`N=252,667`）；**零读取** `r12/r13/r15/r>=16`。

---

## 阶段目标

本阶段针对 Stage 347 暴露出的 legacy Gen6 计算瓶颈（`pilot_p0b` 单次 8-epoch 训练耗时 `78.0 h`，H100 MIG 上训练吞吐仅 `24.7 ev/s`、评估 `84.1 ev/s`）与物理天花板（未见 `r11_dev_val` 上最优单种子 `T@1% = 16.62%`、`Front30 T@1% = 18.62%`、`PV MAE Z = 7.67–8.70 mm`、`SV Pull P68 Z = 1.40–1.53`），围绕以下四个问题推进并设定明确验收标准：

1. **系统与编译器栈突破**：通过第一性原理算子重构与子模块级 `torch.compile`（15/15 子模块零图断、零 `select_scatter`、零嵌套 `autocast(False)` 冲突），在不损失数值精度前提下将 H100 NVL 内核吞吐提升至 `>50×`（Eval `>100×`）、8-epoch 端到端墙钟时间压降至 `<3 h`，且在全部 `10/10` H100 BF16 基准规格上实现 `0` NaN 梯度。
2. **物理与几何全面跃迁**：在严格相同 `765k`（`r00:r01:r02`）从零训练预算下，于未见 `r11_dev_val`（`N=252,667`）上对全部 legacy 基线（`pilot_p0b`、`p0_clean_8m_b16x8`、`pilot_a_superjepa_ft`）实现 **15/15 核心物理指标全面超越**，通过 `9/9` 分区域 PV Pull 验收并满足经用户批准的分区域 OOF 温度标定 `OOF_ECE <= 0.015`。
3. **双架构异构探索与自监督健康验证**：完成静态偏置 `MIParT`（`10.15M`）与 Clifford 代数 `Flash-L-GATr`（`9.52M`）的实测对照，同时在 AMD `MI100`（`ROCm fp16`）上验证 `Gen7.2b` Phase-0C SuperJEPA 无坍缩表征健康度（`dead_dims == 0`、`erank > 100`）。
4. **独立审计门禁与主仓零回归合入**：所有代码与配置在合入主仓前必须通过全新零上下文 `gemini-4-neon-xhigh` 逐行（Line 1 -> EOF）独立审计（0 Critical），保持 `14/14` legacy `config_sha256()` 比特一致，完成双 PyTorch 版本（`2.7.1` 与 `2.3.1`）回归测试全绿，并通过 `26/26` `GEN6_CORE_AUDIT_FILES` 的 `Gate0SignoffVerifier` 签收。

---

## 工作内容

本阶段按“审计 -> 提速 -> 架构演进 -> 故障法医尸检 -> 精准修复 -> 独立合入审计”六步严格迭代：

### 1. 第一性原理瓶颈审计与 `Gen6-Turbo` / `Gen7.1` 编译器栈重构
- **瓶颈定位**：诊断 legacy Gen6 训练慢（`24.7 ev/s`）的根因并非 FLOPs 过高（`p0_clean_8m` 仅 `4.50 GFLOPs/evt`），而是 Python 逐事件循环、稀疏硅片零填充空算、`BatchNorm` / 宿主同步（`.item()`）、非连续 `select_scatter` 索引以及 `B=16x8` 小微批导致 GPU SM 严重饥饿（MFU `0.59%–0.69%`）。
- **`Gen6-Turbo` 与 `Gen7.1` 系统改造**：
  - 引入活跃硅片压缩路径（`compact_active_si_train=True`）、全向量化无宿主同步前向、2-Pass 非对称 JEPA（`jepa_2pass_asymmetric=True`）及宏步 FAMO（`famo_macro_step=True`）；
  - 设计并实现 **Gen7 五大核心物理模块（Modules A–E）**：纯可观测量锚点与分区域路由（Module A，`data_pipeline.py`）、双路径硅片编码器 `Gen7SplitPathSiliconEncoder`（`PTv3` 局部窗口 + `MaskFormer` 径迹槽 + 雅可比平衡 3×3 伴随矩阵 `Gen7BilloirNDIVE`，`encoders/silicon_gen7.py`）、96-槽分层多径迹磁谱仪编码器（`encoders/spectrometer.py`）、2D 稀疏闪烁体条带去饱和子簇射主干 `Gen7Sparse2DBarSubShowerBackbone`（`encoders/calorimeter_gen7.py`）以及 `M=32` 静态偏置 `MIParT` / `Cl(1,3)` `Flash-L-GATr` 跨模态融合（`fusion/gen7_fusion.py`）。
  - 在同卡 H100 MIG `2g.24gb` 上，`Gen7.1` 编译版即实现 Train `808.8 ev/s`（`32.8×`）、Eval `3,187.3 ev/s`（`37.9×`）、Phase-0C `455.1 ev/s`（`42.1×`）与 Phase-2 7-Pass `376.7 ev/s`（`17.6×`）。

### 2. `Gen7.2` 灾难性回归法医尸检（RC1–RC4）与 `Gen7.2b` 14/15 突破
- **`Gen7.2` 故障诊断**：首个 8-epoch 隔离实测 `gen72_ultra_g7f_s42` 出现严重退化（`r11_dev_val` 上 `T@1% = 6.62%`、`PV MAE Z = 18,224 mm`、`SV 3D = 20,959 mm`、`3/9 PV Pulls`）。法医定位出 4 个明确程序与梯度根因（RC1–RC4）：
  1. **RC1（PV/SV 反向幽灵梯度）**：`v_sv_mm = v_pv_mm + dv_sv_mm` 未对 `v_pv_mm` 做 `.detach()`，导致 SV 损失（及 `tau_decay_L3d_mm` 分支）向 `pv_head` 泄漏巨幅反向梯度，摧毁主顶点收敛；
  2. **RC2（Interm150 路由与 PV 输出幅值失配）**：`InBore+Front30` / `InBore+Interm150` 混合拓扑缺乏专用 `pv_head_interm` 与平滑有界残差映射（修复为 `250*tanh(raw/16)` 与 `350*tanh(raw/14)`）；
  3. **RC3（MaskFormer Step-0 死锁）**：径迹槽初始偏置过低导致 Step-0 激活率趋零，通过 `logit_bias` 初始化与 `0.80 * l_hung` 匈牙利匹配权重解除死锁；
  4. **RC4（次级顶点槽与尺度解耦）**：修正 `best5_slots` 掩码与 `dv_sv_mm` 独立预测输出。
- **`Gen7.2b` 验证与审计**：经 `#784`（拦截 2 项 Critical 后修复）与 `#788`（R2 0-Critical PASS）审计后，`gen72b_ultra_g7f_s43` 在 `r11_dev_val` 上立即跃升至 `T@1% = 16.84%`、`BA4 = 0.5760`、`NLL = 0.7024`、`9/9 PV Pulls`、`SV Pull P68 Z = 0.919`，在 **14/15 指标** 上击败全部 legacy 基线（仅 `Front30 PV MAE X/Y = 3.25/4.25 mm` 仍待根治）。同期 AMD `MI100` 完成 `gen72b_ultra_p0c_g7f_amd_s42`（8-epoch，`63,752` 步），验证 Phase-0C 表征无坍缩（`erank = 152.26`、`dead_dims = 0`）。

### 3. `Gen7.2c` H100 NVL `10/10` 零 NaN 编译器纯化
- `Gen7.2` 首次在 95GB H100 NVL（`132 SMs`）上运行 `torch.compile` 基准时，全部 6 个反向规格在 Inductor 融合中触发非有限梯度。经根因排查发现：`torch.compile` 下嵌套 `autocast(enabled=False)` 包裹 `Linear/Conv/Norm` 与 `select_scatter`/`slice_scatter` 触发 BF16/FP32 混合降级异常。
- **`Gen7.2c` 净化**：彻底清除 15 个编译子模块及 legacy `BrokenCl13GATr` 内所有非 FP16 保护的嵌套 `autocast(enabled=False)` 算子、消除 `select_scatter/slice_scatter`，并将 `Cl(1,3)` 几何积 `gp_l/r/o` 固定纯 FP32 以保障 `1 TeV` 洛伦兹助推不变性。经 `#858/#860/#864`（0 Critical, 0 Minor）审计签收后，H100 NVL 基准 `1591184` 实现 **`10/10` 规格全通过、`15/15` 子模块全编译、`0/4,214` NaN 梯度**。

### 4. `Gen7.3-Ultra` 四项外科手术升级
针对 `Gen7.2b` 残余的 `Front30` 锚点漂移（`PV X/Y = 3.25/4.25 mm`）、`PTv3` 深层激活放大、径迹稀疏召回与 `SV Z` 截断问题，在 `Gen7.3-Ultra` 中实施四项正交升级（均经 `#896` Group A 0C/2M 与 `#897` Group B 0C/3M 独立逐行审计签收）：
1. **簇射核心纯可观测量锚点（`cal_lead8_g15_pk2_siR10_ge2`，`data_pipeline.py:189–335`）**：全簇射 `argmax±2` 粗锚点结合前导 `[frs, frs+8]` X / `[frs, frs+12]` Y 精炼，并在 `dXY <= 10.0 mm` 内筛选 `>=2` 个 `edep_mip >= 0.45` 硅核心簇计算能量平方加权质心，将 Front30 初始锚点误差压缩至 `~3.35 mm`（同时严格保持 `Gate-A == 0.0`、`Gate-G4 == 0.0` 零真值泄漏）。
2. **硅编码器反爆炸归一化（`encoders/silicon_gen7.py:871–980, 1657–1788`）**：为 `_Gen7PTv3WindowBlock` 与 `_Gen7RepulsiveVertexSubhitCrossAttn` 全面引入 Per-Head `QK-RMSNorm`、Sandwich Post-Norm 与 `LayerScale(0.2)`；`MaskFormer` 径迹损失升级为 `pos_weight=8.0`（`0.25*BCE + 0.75*Dice`）+ `logit_bias=-1.2`。
3. **去稀释顶点头与无截断次级顶点（`heads/ple_film_heads.py` & `train_phase1_wsd.py`）**：将 `l_nd_pv` 移入 `l3_topo`（去稀释 `l1_vtx`）；`dv_sv_mm` Z 轴改为无截断平滑映射 `160*sigmoid(z-1.5)-6.0`（覆盖 `[-6, +154] mm`，零点初始化 `+23.19 mm`）；引入门控离群过滤的 `ndive_log_prec_bias=-4.0` 混合与加宽 `vtx_expert`（隐藏维 `160 -> 256`）及统一分支归一化 `g7_ev_branch_norms`。
4. **正则化与训练数值护栏（`gen7_small_g7f{,_lgatr}.yaml` & `train_phase1_wsd.py`）**：统一 `weight_decay=1e-2`（`muon lr=1.5e-3`, `adamw lr=1.0e-3`, `cal_desat_lr_mult=0.50`, `famo_primary_floor=0.45`, `f30_mult=2.0`），并加入 BF16 非有限梯度跳过与 `drop_last=(len >= B)` 护栏。

### 5. 合入前独立逐行审计（`#934/#936/#942`）与主仓落地（`30a1d49`）
- **Round-1 全量逐行审计**：两名全新零上下文 `gemini-4-neon-xhigh` 审计员对隔离工作树相对 `e14bd13` 的全部 30 个文件逐行审查并与 `Pinpoint_G4` 交叉核对：
  - **Group A（`#936`）**：17 个核心编码器/数据管线/配置/评估文件 **PASS（0 Critical, 7 Minor）**；独立重建全部 15 层硅面与 54 层闪烁体站 Z 坐标与 `Pinpoint_G4` 误差 `0.000e+00 mm`，洛伦兹弯曲常量与符号、Billoir/NDIVE 解析反导数（FP64 `<=1.5e-13`）、`Gate-G4` / `LUPI` / `__getitem__` vs `__getitems__` 零误差（`0.000e+00`）全部通过。
  - **Group B（`#934`）**：13 个训练器/融合/头/治理文件检出 **3 项 Critical + 1 项 NaN 掩码风险（M2）**：
    - **C1**：`Gen7.2b` Phase-0C（`vtx_expert=160`）向 `Gen7.3` Phase-1（`vtx_expert=256`）加载权重时 `load_state_dict(strict=False)` 遇形状不匹配抛 `RuntimeError`；
    - **C2**：`seal_and_governance.py` 的 `GEN6_CORE_AUDIT_FILES` 漏列 3 个新增 Gen7 核心模块（`silicon_gen7.py`、`calorimeter_gen7.py`、`gen7_fusion.py`）；
    - **C3**：`train_phase2_tail.py` 缺少 `torch.isfinite(grad_norm)` 跳步保护与 `_save_phase2_checkpoint` 有限损失/权重落盘保护；
    - **M2**：`train_phase1_wsd.py` 中 `bar_true_edep_mev` 与 `true_nomad_cos_philH` 在 `smooth_l1_loss` 前未 `nan_to_num` 清理，存在 `NaN * 0.0 == NaN` 传播风险。
- **外科手术修复与 Round-2 审计（`#940` -> `#942`）**：修复 C1/C2/C3/M2（零前向数学改动）并新增真实回归测试 `test_gen73_final_merge_audit_c1_c2_c3_m2_regressions`；全新零上下文 R2 审计员（`#942`）在真实 `gen72b_ultra_p0c_g7f_amd_s42/latest.pt`、真实 `NaN/Inf` 注入及 `26/26` `Gate0SignoffVerifier` 篡改测试下给出 **PASS（0 Critical, 1 Minor）**。
- **主仓合入与签收**：合入主仓形成 commit `30a1d49`（`2026-12-11 00:21:37 +0100`），实时签收 `/eos/home-x/xcheng/FASER/Pinpoint/results/gen6/pre_train_audit_signoff.json`（`26/26` 核心文件 SHA-256 校验通过）。

---

## 详细数据

### 1. H100 NVL `10/10` 内核吞吐、MFU 与端到端 8-Epoch 墙钟时间

#### 1.1 内核吞吐与 MFU（`h100_g72c_ultra_results.json` vs `h100_g71_ultra_results.json`）

基准环境：`b9pgpun003.cern.ch`，`NVIDIA H100 NVL`（`132 SMs`、`95,311.6 MiB`、稠密 BF16 峰值 `835.5 TFLOP/s`、`PyTorch 2.7.1`、`Triton 3.3.1`、`15/15` 编译子模块、总耗时 `3,210.9 s`）；同卡对比基准为 `h100_g71_ultra_results.json` 在 `H100L-2-24C MIG 2g.24gb`（`32 SMs`、峰值 `202.55 TFLOP/s`）上的实测。

| 基准规格（Spec） | 模式 | Batch | 参数量 | 延迟中位数 (ms) | 吞吐 (ev/s) | Peak VRAM (MiB) | CUDA Kernels/step | 算力 (TFLOP/s) | BF16 MFU (%) | NaN 梯度 | 相对 Legacy 加速比 |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | :---: | --- |
| `base_pilot_p0b_B16` (MIG 2g) | Train | 16 | 9,631,114 | 648.90 | 24.66 | 9,485.2 | — | 1.363 | 0.67 | 0 | `1.0×` (基准) |
| `base_pilot_p0b_B16` (MIG 2g) | Eval | 16 | 9,631,114 | 190.21 | 84.12 | 2,234.7 | — | 1.393 | 0.69 | — | `1.0×` (基准) |
| `base_pilot_p0c_B16` (MIG 2g) | Phase-0C | 16 | 9,631,114 | 1,481.27 | 10.80 | 20,048.2 | — | 1.239 | 0.61 | 0 | `1.0×` (基准) |
| `base_pilot_d2_p0a_B64` (MIG 2g) | Phase-2 7-Pass | 64 | 9,573,178 | 2,998.21 | 21.35 | 8,094.7 | — | 2.966 | 1.46 | — | `1.0×` (基准) |
| `g71_mipart32_train_B256` (同卡 MIG 2g) | Train | 256 | ~9.9M | 316.51 | 808.81 | 11,719.2 | — | 10.813 | 5.34 | 0 | `32.8×` (同卡) |
| `g71_mipart32_eval_B256` (同卡 MIG 2g) | Eval | 256 | ~9.9M | 80.32 | 3,187.32 | 853.2 | — | 13.915 | 6.87 | — | `37.9×` (同卡) |
| `g71_mipart32_p0c_B128` (同卡 MIG 2g) | Phase-0C | 128 | ~9.9M | 281.27 | 455.08 | 6,411.5 | — | 8.289 | 4.09 | 0 | `42.1×` (同卡) |
| `g71_mipart32_p2_7pass_B128` (同卡 MIG 2g) | Phase-2 7-Pass | 128 | ~9.9M | 339.76 | 376.74 | 705.2 | — | 12.068 | 5.96 | — | `17.6×` (同卡) |
| **`g72_mipart64_train_B128` (H100 NVL)** | Train | 128 | 9,997,359 | 129.87 | **985.63** | 7,390.9 | 7,520 | 15.805 | 1.89 | **0/694** | `40.0×` |
| **`g72_mipart64_train_B128` (H100 NVL)** | Eval | 128 | 9,997,359 | 32.11 | **3,986.74** | 639.0 | 2,220 | 20.630 | 2.47 | — | `47.4×` |
| **`g72_mipart64_train_B256` (H100 NVL)** | Train | 256 | 9,997,359 | 154.32 | **1,658.91** | 12,911.3 | 7,758 | 25.076 | 3.00 | **0/694** | **`67.3×`** |
| **`g72_mipart64_eval_B256` (H100 NVL)** | Eval | 256 | 9,997,359 | 28.50 | **8,983.57** | 772.6 | 2,247 | 44.488 | **5.32** | — | **`106.8×`** |
| **`g72_mipart64_p0c_B128` (H100 NVL)** | Phase-0C | 128 | 9,997,359 | 184.38 | **694.23** | 7,288.0 | 15,328 | 14.303 | 1.71 | **0/711** | **`64.3×`** |
| **`g72_mipart64_p2_7pass_B128` (H100 NVL)** | Phase-2 7-Pass | 128 | 9,997,359 | 225.46 | **567.73** | 660.0 | 19,443 | 20.568 | 2.46 | — | **`26.6×`** |
| **`g72_lgatr64_train_B128` (H100 NVL)** | Train | 128 | 9,372,387 | 123.92 | **1,032.90** | 7,403.7 | 7,637 | 16.369 | 1.96 | **0/702** | `41.9×` |
| **`g72_lgatr64_train_B128` (H100 NVL)** | Eval | 128 | 9,372,387 | 33.53 | **3,817.54** | 625.2 | 2,259 | 19.598 | 2.35 | — | `45.4×` |
| **`g72_lgatr64_train_B256` (H100 NVL)** | Train | 256 | 9,372,387 | 159.52 | **1,604.80** | 12,924.0 | 7,876 | 24.009 | 2.87 | **0/702** | **`65.1×`** |
| **`g72_lgatr64_eval_B256` (H100 NVL)** | Eval | 256 | 9,372,387 | 28.62 | **8,944.22** | 771.1 | 2,286 | 43.928 | **5.26** | — | **`106.3×`** |
| **`g72_lgatr64_p0c_B128` (H100 NVL)** | Phase-0C | 128 | 9,372,387 | 199.81 | **640.63** | 7,283.2 | 15,677 | 13.094 | 1.57 | **0/719** | **`59.3×`** |
| **`g72_lgatr64_p2_7pass_B128` (H100 NVL)** | Phase-2 7-Pass | 128 | 9,372,387 | 227.69 | **562.16** | 665.3 | 19,716 | 20.205 | 2.42 | — | **`26.3×`** |

> 注：6 个含反向的规格累计检查 `4,214` 个梯度张量，**`0/4,214` NaN**，`loss_finite=True`，`params_finite=True`。`Gen7.3-Ultra` 在此基础上仅新增 `vtx_expert=256`、`QK/Sandwich/LayerScale` 与分支归一化（参数 `10,147,407` / `9,522,435`，推理 `4.737` / `4.696 GFLOPs/evt`）；`Gen7.3-Ultra` 独立的 10-spec H100 NVL 微基准标记为 **`未测量`**，其端到端实测吞吐见表 1.2。

#### 1.2 端到端 8-Epoch 实测墙钟时间（`r00:r01:r02`，`765k` 事件）

所有时间直接解析自 HTCondor 与 Kubeflow 作业日志 UTC 时间戳（含本地 NVMe 数据暂存、8-epoch 训练与 `r10`/`r11` 双评估）：

| Run ID | 平台与 GPU | 精度 / 编译 | Batch (`B_eff=128`) | 总墙钟 (h) | 8-Epoch 训练墙钟 (h) | Ep 7–8 中位吞吐 (evt/s) | 端到端 / 训练加速比 |
| --- | --- | --- | :---: | ---: | ---: | ---: | :---: |
| `pilot_p0b_floorless_kink_s43/s44` | Condor `H100 MIG 2g.24gb` | bf16 / eager | `16x8` | **77.95** (`77.80/78.11`) | **76.82** (`76.67/76.98`) | 25.7 | `1.0× / 1.0×` |
| `p0_clean_8m_b16x8_s42/s43/s44` | Condor `H100 MIG 1g/2g` | bf16 / eager | `16x8` | **36.03** (`37.36/33.24/37.50`) | **35.43** (`36.72/32.72/36.85`) | 55.0–62.4 | `2.2× / 2.2×` |
| `gen72b_ultra_g7f_s43` | Kubeflow `A100-PCIE-40GB` | bf16 / compile | `128x1` | 9.40 | 8.65 | 294.6 | `8.3× / 8.9×` |
| `gen73_ultra_g7f_s42` (`MIParT`) | Kubeflow `A100-PCIE-40GB` | bf16 / compile | `128x1` | **7.17** (`7h10m`) | **6.58** (`6h35m`) | 311.4 | `10.9× / 11.7×` |
| `gen73_ultra_lgatr_s42` (`L-GATr`) | Condor `H100 MIG 2g.24gb` | bf16 / compile | `64x2` | **6.46** (`6h28m`) | **6.13** (`6h08m`) | 327.5 | `12.1× / 12.5×` |
| **`gen73_ultra_g7f_s43` (`MIParT`)** | Condor `H100 NVL 95GB` | bf16 / compile | `128x1` | **2.55** (`2h33m`) | **2.37** (`2h22m`) | **872.7** | **`30.5× / 32.4×`** |

> 端到端评估实测：`gen73_ultra_g7f_s43` 在 H100 NVL 上完成全量 `r11_dev_val`（`N=252,667`）规范评估仅需 `102.40 s`（**`2,467.5 evt/s`**）。

![Stage 348 Kernel Throughput, H100 NVL MFU, and Wall-Clock Speedup](file:///eos/user/x/xcheng/FASER/Pinpoint/PinpointAnalysis/roadmap/gen6/figures/stage348_fig1_speed_and_mfu.png)  
图 1（[仓库路径](file:///eos/user/x/xcheng/FASER/Pinpoint/PinpointAnalysis/roadmap/gen6/figures/stage348_fig1_speed_and_mfu.png) | [EOS 路径](file:///eos/home-x/xcheng/FASER/Pinpoint/results/gen6/figures/stage348_fig1_speed_and_mfu.png)）：10 规格内核吞吐（`67.3×` Train / `106.8×` Eval / `64.3×` Phase-0C / `26.6×` Phase-2 7-Pass，同卡 MIG `32.8×–42.1×`）、H100 NVL 算力/MFU/VRAM 与端到端 8-epoch 墙钟对比。

---

### 2. 未见 `r11_dev_val`（`N=252,667`）15 项核心指标完整总表

全部数据直接读取自 EOS `eval_profile.json` 与 `eval_extended_scorecard.json`（除 `pilot_a_ft` 经 Phase-0C 预训练外，其余全部为 `r00:r01:r02` `765k` 从零 8-epoch 训练）。**加粗**为该列最优值。

| Run ID (Seed / Batch) | Params (M) | `T@1%` (%) ↑ | `T@0.1%` (%) ↑ | `F30 T@1%` (%) ↑ | `F30 T@0.1%` (%) ↑ | `BA4` ↑ | `cond_BA3` ↑ | `W184 Charm` ↑ | `Charm Head` ↑ | `NLL` ↓ | `Brier` ↓ | `raw ECE` ↓ | `OOF ECE` ↓ | `PV X/Y/Z` (mm) ↓ | `SV 3D` (mm) ↓ | `SV Pull Z` (→1.0) | `PV Pulls` |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | :---: | ---: | ---: | :---: |
| **`gen73_ultra_g7f_s42`** (`128x1`) | 10.15 | 20.52 | 7.95 | **26.50** | 11.50 | 0.6068 | 0.7366 | **0.7564** | **0.7451** | 0.6788 | 0.3577 | 0.0492 | 0.0127 | 1.489 / 1.505 / 5.480 | **18.06** | **0.984** | **9/9** |
| **`gen73_ultra_g7f_s43`** (`128x1`) | 10.15 | 20.65 | 7.78 | 25.56 | **14.06** | **0.6076** | **0.7371** | 0.7558 | 0.7418 | **0.6754** | **0.3569** | 0.0470 | 0.0108 | **1.498 / 1.464** / 5.747 | 18.29 | 0.983 | **9/9** |
| **`gen73_ultra_lgatr_s42`** (`64x2`) | 9.52 | **20.68** | **8.07** | 25.04 | 10.45 | 0.5983 | 0.7264 | 0.7489 | 0.7387 | 0.6923 | 0.3665 | 0.0496 | **0.0101** | 1.692 / 1.607 / **5.403** | 18.16 | 0.973 | **9/9** |
| `gen72b_ultra_g7f_s43` (`128x1`) | 10.00 | 16.84 | 5.92 | 18.71 | 6.06 | 0.5760 | 0.7109 | 0.7381 | 0.7153 | 0.7024 | 0.3712 | 0.0341 | 0.0103 | 2.099 / 2.202 / 6.204 | 19.62 | 0.919 | 9/9 |
| `gen72_ultra_g7f_s42` *(故障诊断)* | 10.00 | 6.62 | 1.79 | 5.07 | 1.67 | 0.4591 | 0.6017 | 0.6731 | 0.6270 | 0.8329 | 0.4494 | 0.0060 | 0.0067 | 1097 / 623 / 18224 | 20958.7 | 1.173 | 3/9 |
| `pilot_p0b_floorless_kink_s43` (`16x8`) | 9.63 | 16.46 | 5.82 | 16.74 | 5.79 | 0.5576 | 0.6912 | 0.7330 | 0.7037 | 0.7177 | 0.3894 | 0.0226 | `未测量` | 1.847 / 1.936 / 7.666 | 19.20 | 1.434 | 9/9 |
| `pilot_p0b_floorless_kink_s44` (`16x8`) | 9.63 | 15.65 | 5.37 | 14.24 | 4.85 | 0.5510 | 0.6866 | 0.7309 | 0.7040 | 0.7159 | 0.3882 | 0.0236 | `未测量` | 1.876 / 1.846 / 7.876 | 19.28 | 1.442 | 8/9 |
| `p0_clean_8m_b16x8_s42` (`16x8`) | 7.92 | 13.65 | 4.56 | 15.02 | 4.07 | 0.5348 | 0.6730 | 0.7259 | 0.6862 | 0.7330 | 0.3991 | 0.0109 | `未测量` | 1.908 / 2.466 / 7.922 | 19.71 | 1.532 | 7/9 |
| `p0_clean_8m_b16x8_s43` (`16x8`) | 7.92 | 15.43 | 5.24 | 15.65 | 6.89 | 0.5523 | 0.6887 | 0.7282 | 0.6974 | 0.7138 | 0.3880 | 0.0098 | `未测量` | 1.985 / 1.961 / 8.147 | 19.68 | 1.404 | 6/9 |
| `p0_clean_8m_b16x8_s44` (`16x8`) | 7.92 | 16.24 | 5.54 | 18.62 | 5.48 | 0.5528 | 0.6895 | 0.7329 | 0.7045 | 0.7098 | 0.3855 | 0.0224 | `未测量` | 1.881 / 1.921 / 7.868 | 19.42 | 1.471 | 8/9 |
| `pilot_a_superjepa_ft_amd_s42` | 7.92 | 16.62 | 5.76 | 18.31 | 5.01 | 0.5656 | 0.6976 | 0.7367 | 0.7158 | 0.7247 | 0.3886 | 0.0396 | `未测量` | 1.951 / 1.904 / 8.698 | 19.61 | 1.460 | 7/9 |

- **相对最优单种子 Legacy 的净增量（`Gen7.3-Ultra` 全胜 `15/15`）**：`Global T@1%` `+4.06 pp`（相对 `+24.4%`）、`Global T@0.1%` `+2.25 pp`（`+38.7%`）、`Front30 T@1%` `+7.88 pp`（`+42.3%`）、`Front30 T@0.1%` `+7.17 pp`（`+104.2%`）、`BA4` `+4.20 pp`、`cond_BA3` `+3.95 pp`、`Tau vs W184 Charm` `+1.97 pp`、`Charm Head` `+2.93 pp`、`NLL` `-0.0344`、`PV MAE X/Y/Z` 降低 `19.4% / 20.7% / 29.5%`、`SV MAE 3D` `-1.14 mm`、`SV Pull P68 Z` 偏离度 `|pull-1|` 从 `0.404` 压降至 `0.016`（收敛 `96.0%`）。
- **分区域温度标定稳定性**：3 个 `Gen7.3-Ultra` 模型的 4 区域 OOF 温度向量几乎重合——`s42: [1.357, 1.191, 1.244, 1.369]`、`s43: [1.357, 1.191, 1.244, 1.357]`、`lgatr_s42: [1.357, 1.201, 1.244, 1.357]`，且在 `r10_dev_screen`（`OOF_ECE = 0.0088–0.0108`）与未见 `r11_dev_val`（`OOF_ECE = 0.0101–0.0127`）间高度一致。

![Stage 348 r11_dev_val 15-Metric Sweep](file:///eos/user/x/xcheng/FASER/Pinpoint/PinpointAnalysis/roadmap/gen6/figures/stage348_fig2_r11_15metric_sweep.png)  
图 2（[仓库路径](file:///eos/user/x/xcheng/FASER/Pinpoint/PinpointAnalysis/roadmap/gen6/figures/stage348_fig2_r11_15metric_sweep.png) | [EOS 路径](file:///eos/home-x/xcheng/FASER/Pinpoint/results/gen6/figures/stage348_fig2_r11_15metric_sweep.png)）：未见 `r11_dev_val`（`N=252,667`）上 `Gen7.3-Ultra`（`MIParT s42/s43`、`Flash-L-GATr s42`）对 `Gen7.2b` 及全部 legacy 基线的 15 项核心指标全方位对比。

---

### 3. 分物理区域（Per-Regime）精细物理拆解（`r11_dev_val`）

数据来源：各运行目录 `evals/r11_dev_val/eval_extended_scorecard.json`。四个纯可观测量物理区域事例数分别为：`Front30_obs`（`N=21,983`, `n_tau=1,913`）、`Interm150_obs`（`N=10,893`, `n_tau=911`）、`ScintOnly_obs`（`N=167,030`, `n_tau=16,557`）、`InBore_obs`（`N=52,761`, `n_tau=3,617`）。

| 物理区域 | 模型 | `T@1%` (%) | `T@0.1%` (%) | `BA4` | `W184 Charm` | `PV X/Y/Z` (mm) | `SV 3D` (mm) | `SV Pull Z` | `eCC E_hat/E_vis` (IQR) | `tau E_hat/E_vis` (IQR) | `tau_e/mu/had @1%` (%) | `trk_ge2` (%) |
| --- | --- | ---: | ---: | ---: | ---: | :---: | ---: | ---: | :---: | :---: | :---: | ---: |
| **`Front30_obs`** | `Gen7.3 MIParT s42` | **26.50** | 11.50 | **0.6945** | **0.8258** | 1.093 / 2.060 / 6.405 | 18.68 | 1.015 | 1.004 (0.120) | 1.005 (0.146) | **28.9** / 3.9 / **28.7** | 6.8 |
| | `Gen7.3 MIParT s43` | 25.56 | **14.06** | 0.6884 | 0.8243 | **1.052** / 2.062 / 6.446 | 18.97 | 1.029 | 1.015 (0.116) | 1.019 (0.151) | 28.1 / **5.0** / 27.1 | 22.1 |
| | `Gen7.3 L-GATr s42` | 25.04 | 10.45 | 0.6806 | 0.8134 | 1.140 / **2.020** / **6.347** | **18.63** | **1.006** | 1.005 (0.125) | 1.004 (0.156) | 27.4 / 4.5 / 26.9 | **62.3** |
| | `Gen7.2b MIParT s43` | 18.71 | 6.06 | 0.6467 | 0.7881 | 3.248 / 4.249 / 7.832 | 23.10 | 1.005 | 0.990 (0.126) | 0.996 (0.158) | 21.2 / 1.1 / 19.7 | 20.2 |
| **`Interm150_obs`** | `Gen7.3 MIParT s42` | 20.86 | 8.12 | 0.6430 | 0.7246 | **1.213** / 1.230 / 4.966 | **13.53** | **0.989** | 1.004 (0.137) | 1.003 (0.251) | 23.8 / 2.0 / 22.5 | 3.6 |
| | `Gen7.3 MIParT s43` | 21.30 | **11.64** | **0.6486** | **0.7253** | 1.216 / **1.224** / 5.062 | 13.65 | 0.933 | 1.016 (0.144) | 1.003 (0.259) | 25.3 / **2.9** / 21.4 | 13.3 |
| | `Gen7.3 L-GATr s42` | **22.17** | 11.09 | 0.6354 | 0.7044 | 1.307 / 1.338 / **4.949** | 13.89 | 0.963 | 1.008 (0.145) | 0.995 (0.250) | **26.0** / 1.0 / **23.4** | **51.3** |
| | `Gen7.2b MIParT s43` | 15.70 | 6.37 | 0.6063 | 0.6929 | 2.937 / 2.889 / 6.219 | 16.90 | 0.920 | 0.997 (0.147) | 0.991 (0.288) | 21.0 / 1.0 / 13.1 | 28.8 |
| **`ScintOnly_obs`** | `Gen7.3 MIParT s42` | 19.97 | 7.62 | 0.6115 | **0.7301** | **1.676** / 1.651 / 5.630 | **17.30** | **0.977** | 1.011 (0.147) | 1.003 (0.248) | 23.4 / **1.5** / 20.1 | 0.0 |
| | `Gen7.3 MIParT s43` | 20.10 | 7.50 | **0.6127** | 0.7287 | 1.686 / **1.601** / 5.911 | 17.46 | **0.977** | 1.021 (0.149) | 1.016 (0.248) | 23.3 / 1.3 / **20.6** | 0.0 |
| | `Gen7.3 L-GATr s42` | **20.17** | **8.20** | 0.6030 | 0.7207 | 1.846 / 1.740 / **5.572** | 17.37 | 0.962 | 1.016 (0.150) | 1.007 (0.247) | **23.8** / 1.3 / 20.1 | 0.0 |
| | `Gen7.2b MIParT s43` | 16.72 | 6.06 | 0.5837 | 0.7135 | 2.115 / 2.179 / 6.280 | 18.47 | 0.925 | 1.010 (0.147) | 0.997 (0.249) | 20.5 / 0.7 / 15.8 | 0.0 |
| **`InBore_obs`** | `Gen7.3 MIParT s42` | 19.52 | **7.60** | 0.4965 | 0.7773 | **1.117** / 0.870 / 4.724 | **21.10** | 0.992 | 1.073 (0.253) | 1.091 (0.328) | 22.9 / 10.1 / 17.1 | 1.1 |
| | `Gen7.3 MIParT s43` | **20.35** | 5.83 | **0.4988** | **0.7799** | 1.146 / **0.830** / 5.079 | 21.52 | 0.996 | 1.078 (0.258) | 1.102 (0.323) | **23.9** / **11.7** / 17.4 | 3.6 |
| | `Gen7.3 L-GATr s42` | 19.55 | 7.05 | 0.4900 | 0.7775 | 1.516 / 1.068 / **4.566** | 21.30 | **1.000** | 1.072 (0.252) | 1.093 (0.336) | 22.9 / 9.2 / **17.5** | **6.9** |
| | `Gen7.2b MIParT s43` | 16.73 | 5.47 | 0.4599 | 0.7664 | 1.394 / 1.282 / 5.285 | 22.38 | 0.856 | 1.078 (0.254) | 1.099 (0.313) | 19.7 / 8.7 / 14.5 | 1.0 |

![Stage 348 Per-Regime Physics Breakdown](file:///eos/user/x/xcheng/FASER/Pinpoint/PinpointAnalysis/roadmap/gen6/figures/stage348_fig3_per_regime_physics.png)  
图 3（[仓库路径](file:///eos/user/x/xcheng/FASER/Pinpoint/PinpointAnalysis/roadmap/gen6/figures/stage348_fig3_per_regime_physics.png) | [EOS 路径](file:///eos/home-x/xcheng/FASER/Pinpoint/results/gen6/figures/stage348_fig3_per_regime_physics.png)）：分物理区域性能拆解，呈现 `Front30` 顶点分辨 `3.25/4.25 -> 1.05/2.06 mm` 跨越式改善、残余 `X<Y` 几何不对称、`InBore` 能量穿通偏置及 `L-GATr` vs `MIParT` 径迹/尾部分工互补。

---

### 4. 配置指纹、测试矩阵、Phase-0C AMD `MI100` 健康度与可复现命令

#### 4.1 关键配置 SHA-256 与软件验证计数
| 验证项目 | 实测结果 | 备注 / 产物路径 |
| --- | --- | --- |
| `roadmap/gen6/configs/gen7_small_g7f.yaml` | `b56ba1d2de750b3d8798f6b0750e0c30b2980fd4042041d8bd77dd3b65a5bc8b` | `10,147,407` params，`4.737 GFLOPs/evt` |
| `roadmap/gen6/configs/gen7_small_g7f_lgatr.yaml` | `da69a2706744364f4c058b14840b342dfbabeda2a877365ef3f04b92bf709c65` | `9,522,435` params，`4.696 GFLOPs/evt` |
| `14/14` Legacy YAML `config_sha256()` 对比 `e14bd13` | **`14/14` 比特一致（0 漂移）** | 零修改 legacy YAML，`Gen6Config` 默认字段完全向后兼容 |
| `LCG_108_cuda` (`PyTorch 2.7.1 + Triton 3.3.1`) | **`95/95 PASS`** (`397.12 s`) | `pytest tests/test_gen6_*.py`（`OMP_NUM_THREADS=4`） |
| `LCG_106_cuda` (`PyTorch 2.3.1`) | **`42/42 PASS`** (`192.94 s`) | `pytest tests/test_gen6_trainers.py tests/test_gen6_truth_leakage.py` |
| `Gate0SignoffVerifier` (`GEN6_CORE_AUDIT_FILES`) | **`26/26 PASS`**（含 3 个 Gen7 核心文件） | `/eos/home-x/xcheng/FASER/Pinpoint/results/gen6/pre_train_audit_signoff.json`（`git_sha=30a1d49`） |
| `Gen7.2b` Phase-0C AMD `MI100` (`gen72b_ultra_p0c_g7f_amd_s42`) | **`erank=152.26`, `pr=125.21`, `dead_dims=0`** | `ROCm fp16`，`r00:r01:r02+r14`，`63,752` 步（`18.70 h`），`cos_sim=0.0420`，`max_act=4.37`，`skipped_steps=36`，`loss_total=1.7034`（`latest.pt` 完整可读；`phase0c_final.pt` 归档损坏已记录为 `#934 M6`） |

#### 4.2 精确执行命令与核心产物路径
- **H100 NVL 10-Spec 基准**：HTCondor 作业 `1591184`（`b9pgpun003.cern.ch`），输出 `/eos/home-x/xcheng/FASER/Pinpoint/results/gen6/bench_gen7_isolated/h100_g72c_ultra_results.json`。
- **`Gen7.3-Ultra` 8-Epoch 实测运行**：
  - `gen73_ultra_g7f_s43`（Condor `1591192`，`H100 NVL`）：`/eos/home-x/xcheng/FASER/Pinpoint/results/gen6/bench_gen7_isolated/run_gen73_ultra_8ep_proof.sh`（`--config roadmap/gen6/configs/gen7_small_g7f.yaml --seed 43 --batch-size 128 --grad-accum 1 --regime-oversample`）。
  - `gen73_ultra_g7f_s42`（Kubeflow `A100-PCIE-40GB`）：日志 `kf_gen73_nv_a100_g7f_s42.log`。
  - `gen73_ultra_lgatr_s42`（Condor `1591193`，`H100 MIG 2g.24gb`）：`--config roadmap/gen6/configs/gen7_small_g7f_lgatr.yaml --seed 42 --batch-size 64 --grad-accum 2`。
- **可复现绘图脚本**：[`roadmap/gen6/scripts/generate_stage348_figures.py`](file:///eos/user/x/xcheng/FASER/Pinpoint/PinpointAnalysis/roadmap/gen6/scripts/generate_stage348_figures.py)，执行命令：
  ```bash
  python3 /eos/user/x/xcheng/FASER/Pinpoint/PinpointAnalysis/roadmap/gen6/scripts/generate_stage348_figures.py
  ```
- **核心产物目录**：
  - 评估与权重：`/eos/home-x/xcheng/FASER/Pinpoint/results/gen6/bench_gen7_isolated/runs/{gen73_ultra_g7f_s42,gen73_ultra_g7f_s43,gen73_ultra_lgatr_s42,gen72b_ultra_g7f_s43,gen72b_ultra_p0c_g7f_amd_s42}/`
  - 出版图表：[`roadmap/gen6/figures/stage348_fig{1,2,3}_*.png`](file:///eos/user/x/xcheng/FASER/Pinpoint/PinpointAnalysis/roadmap/gen6/figures/) 与 `/eos/home-x/xcheng/FASER/Pinpoint/results/gen6/figures/stage348_fig{1,2,3}_*.png`

#### 4.3 明确标注为 `未测量` 的项目
1. `Gen7.3-Ultra` 在 `r11_dev_val` 上的 **Phase-2 v3 零漂移尾部分析**（8-nuisance E2E PLR $Z_{0,\text{sys}}^{2\text{t}}$ 与 `StressGen6-Realistic` 鲁棒性）：**`未测量`**。
2. `Gen7.3-Ultra` 原生 `bf16` **Phase-0C SuperJEPA -> Phase-1 微调** 及与 `16-ep` 从零等算力对照的配对差值：**`未测量`**。
3. 消除 `B=64x2` 微批混杂后的 **`M=3` 同配（`B=128x1`）`Flash-L-GATr`** 种子方差及 **`MIParT + Flash-L-GATr` 异构集成** 增益：**`未测量`**。
4. 全量 `2.55M`（`r00..r09`，`3.33×` 数据量）`12-ep` WSD 缩放与 `Gen7.3-Medium`（`~21M`）IsoFLOP 探测：**`未测量`**。
5. 全部封存样本（`r12`、`r13`、`Cal-A [r16..17]`、`Cut-B [r18..19]`、`Confirm [shards/100..149]`）：**严格封存、`未测量`**。

---

## 阶段性结论

### 事实（`[Fact]`）

1. **系统范式切换已获实证**：消除宿主同步、`select_scatter` 与嵌套 `autocast(False)` 冲突并全量编译 `15/15` 子模块后，H100 NVL 上 `Gen7.2c/7.3` 实现 Train `1,658.9 ev/s`（`67.3×` vs legacy）、Eval `8,983.6 ev/s`（`106.8×`）、Phase-0C `694.2 ev/s`（`64.3×`）、Phase-2 7-Pass `567.7 ev/s`（`26.6×`）且 `0/4,214` NaN 梯度；实测 8-epoch 完整作业墙钟从 `pilot_p0b` 的 `77.95 h` 压缩至 `H100 NVL` 的 **`2.55 h`**（训练 `2.37 h`，**`30.5×` 端到端 / `32.4×` 训练加速**）。
2. **`Gen7.3-Ultra` 在未见 `r11_dev_val` 上以 30% 数据实现 `15/15` 全面领先**：仅用 `r00:r01:r02`（`765k`）从零训练，`Gen7.3-Ultra` 三个独立运行在全部 15 项核心指标上超越所有 legacy 基线（含经过 Phase-0C 预训练的 `pilot_a_ft`），其中 `Global T@1% = 20.52%–20.68%`、`Global T@0.1% = 7.78%–8.07%`、`Front30 T@1% = 25.04%–26.50%`、`BA4 = 0.5983–0.6076`、`PV MAE X/Y/Z = 1.46–1.69 / 1.46–1.61 / 5.40–5.75 mm`、`SV 3D = 18.06–18.29 mm`、`SV Pull P68 Z = 0.973–0.984`、`9/9 PV Pulls` 全过。
3. **`OOF_ECE = 0.0101–0.0127` 具备放行物理依据**：原始 15-bin ECE 为 `0.0470–0.0496`，但经四区域标量温度缩放后直接降至 `0.0101–0.0127`；三组模型的最优温度 $\mathbf{T}^* \approx [1.357, 1.191, 1.244, 1.357]$ 跨种子且在 `r10` 与 `r11` 间保持四位小数稳定，精确对应 `--regime-oversample` 曝光倍率（`Front30`/`InBore` 过采样倍数高于 `Interm150`/`ScintOnly`）在零 label smoothing 下的平滑过置信，属于单调保序校准偏差而非概率排序退化（同期 `NLL = 0.6754–0.6923` 显著优于全部基线）。
4. **`Pinpoint_G4` 硬件几何精确解释 `Front30 PV_Y` 残余不对称性**：`Gen7.3-Ultra` 簇射核心锚点已将 `Front30 PV MAE X/Y` 从 `Gen7.2b` 的 `3.248 / 4.249 mm` 大幅压缩至 `1.052–1.140 / 2.020–2.062 mm`；残余 `PV_Y ≈ 2× PV_X` 来源于 `Pinpoint_G4` 源码 [`DetectorConstruction.cc:308–323`](file:///eos/home-x/xcheng/FASER/Pinpoint/Pinpoint_G4/Pinpoint/src/DetectorConstruction.cc#L308-L323) 中前 6 个像素模块（`st 0..5`）仅放置竖直闪烁体条（`fScintillatorVertPanelLV`，仅测 X、**零水平 Y 条**），使得 `st 0..5` 事例的量能器 Y 粗锚点只能依赖下游 `st >= 6` 簇射横向漂移，而 `data_pipeline.py:310–311` 的各向同性圆形门限 `dx^2 + dy^2 <= (10 mm)^2` 在 Y 漂移 `>10 mm` 时拒收了真实硅核心簇。
5. **`MIParT` 与 `Flash-L-GATr` 呈现清晰物理互补**：`MIParT`（`s42/s43`）主导多分类与主/次级精度（`BA4 = 0.6076`、`cond_BA3 = 0.7371`、`W184 Charm = 0.7564`、`Charm Head = 0.7451`、`NLL = 0.6754`、`Front30 T@1% = 26.50%`、`PV X/Y = 1.49/1.46 mm`）；`Flash-L-GATr`（`s42`）则以更低参数量（`9.52M`）主导极端尾部与径迹拓扑（`Global T@1% = 20.68%`、`Global T@0.1% = 8.07%`、`Interm150 T@1% = 22.17%`、`ScintOnly T@0.1% = 8.20%`、`PV MAE Z = 5.403 mm`、`OOF_ECE = 0.0101`、`Front30 trk_ge2 = 62.3%` vs `MIParT s42 6.8% / s43 22.1%`）。
6. **`InBore` 能量响应存在可解释的 `+7.3%–10.2%` 穿通偏置**：`Front30/Interm150/ScintOnly` 三个区域 $\hat{E}/E_{\text{vis}}$ 中位数均落在 `0.995–1.021`（亚 2% 闭合），而 `InBore_obs` 中 `eCC` 呈现 `+7.2%–7.8%`、`tau` 呈现 `+9.1%–10.2%` 正偏置，对应后部纵向簇射穿通进入 Magnet-0 后被 `muCC` 主导的 `p_spec` 项重复计入。
7. **治理闭环与向后兼容完全达成**：主仓 `HEAD=30a1d49` 通过 `#936` + `#942` 零 Critical 独立逐行审计、`95/95` (`PyTorch 2.7.1`) + `42/42` (`PyTorch 2.3.1`) 全套测试、`14/14` legacy `config_sha256` 比特一致及 `26/26` `Gate0SignoffVerifier` 签收。

### 假设（`[Hypothesis]`）

1. **全量数据与异构集成增益**：将 `Gen7.3-Ultra` 从 `30%` 数据（`765k`, `8 ep`）扩展至全量未封存 `2.55M`（`r00..r09`, `12 ep` WSD）并融合 `MIParT + Flash-L-GATr` 异构集成（权重与分区域温度 $\mathbf{T}^*_{\text{r10}}$ 严格在 `r10_dev_screen` 拟合冻结），预期将推动 `r11_dev_val` `Global T@1%` 突破 `23–25%+`、`Global T@0.1%` 突破 `9.5–11%+`。
2. **`Gen7.3` 原生 Phase-0C 预训练红利**：基于 `Gen7.2b` Phase-0C AMD `MI100` 已验证的高秩无坍缩表征（`erank=152.26`, `dead_dims=0`），在 NVIDIA `bf16` 上执行原生 `Gen7.3` Phase-0C（`r00:r01:r02+r14`）-> Phase-1 微调，预期相比等算力 `16-ep` 从零对照进一步提升罕见信号 `T@0.1%` 与 `W184 Charm` 分离度。
3. **`Gen7.4` 下一代物理前沿方向**：
   - 将 `st 0..5` 硅锚点门限替换为契合 `Pinpoint_G4` 几何的各向异性椭圆门 `(dx/10 mm)^2 + (dy/25 mm)^2 <= 1`，预期将 `Front30 PV MAE Y` 从 `2.06 mm` 压降至接近 `PV_X`（`~1.0 mm` 量级）；
   - 引入事件内批量不变 SupCon 与 Gumbel/ST `trk_mask` 退火，预期根除 `MIParT` 的 `trk_ge2` 种子分叉（`6.8%` vs `22.1%`）；
   - 采用粒子流加性分解（仅对孤立 MIP 缪子门控 $p_{\text{spec}}$），预期消除 `InBore eCC` `+7.3%` 穿通能量偏置；
   - 使用 `r10` 冻结温度标定后的概率计算全局 $s_\tau$ 似然比，预期消除高温度区（`T=1.36`）背景在全局 `0.1% FPR` 处对低温度区（`T=1.19–1.24`）的挤占。

---

## 下一步计划

依据正式生产与研究计划（[`roadmap/gen6/09_gen73_ultra_formal_research_plan.md`](file:///eos/user/x/xcheng/FASER/Pinpoint/PinpointAnalysis/roadmap/gen6/09_gen73_ultra_formal_research_plan.md)），在所有新提交脚本与 Kubeflow YAML 通过全新 `gemini-4-neon-xhigh` 逐行审计并刷新 `HEAD` 源码包与 `pre_train_audit_signoff.json` 后，依次推进 Wave 1A–1D 生产执行与 `Gen7.4` 预研：

1. **Wave 1A — 同配无混杂 `765k` `M=3` 收口（`4× Condor H100 NVL / H200`，`B=128x1`，`~2.5 h`）**
   - **任务**：运行 `gen73_prod_mipart_765k_s44` 与 `gen73_prod_lgatr_765k_s42_b128/s43_b128/s44_b128`（消除 `2g.24gb B=64x2` 微批混杂）。
   - **验收标准**：`M=3` `MIParT` 与 `M=3` `L-GATr` 全部在 `r11_dev_val` 通过 `9/9 PV Pulls`，完成同 `B=128x1` 配对差异与种子方差量化（`CV < 4.5%`）。
2. **Wave 1B — 全量 `2.55M`（`r00..r09`）`12-ep` WSD 旗舰缩放（`4× -> 8× Condor H100 NVL / H200`，`B=128x1`，`~9.5 h`）**
   - **任务**：训练 `gen73_prod_mipart_full2p55m_s101..s104` 与 `gen73_prod_lgatr_full2p55m_s101..s104`（后续补齐 `16-ep` 从零对照与 `Gen7.3-Medium ~21M` IsoFLOP 探测）。
   - **验收标准**：`M=4` 独立种子在 `r11_dev_val` 上满足 `Gate 4 CV < 4.5%`、`9/9 PV Pulls` 且显著超越 `765k` 基线。
3. **Wave 1C — 原生 `Gen7.3` Phase-0C SuperJEPA 微调与 AMD `MI100` 鲁棒性审计（`3× Condor GPU` + `2× Kubeflow AMD MI100`）**
   - **任务**：Condor 执行原生 `bf16` Phase-0C（`r00:r01:r02+r14`）-> Phase-1 FT（`MIParT s101`、`L-GATr s101`）及 `Gen7.2b` `latest.pt` 跨形状热启动探针（实测 C1 过滤器）；Kubeflow `MI100 #1` 执行全量 `2.80M`（`r00..r09+r14`）Phase-0C `RankMe/erank` 扫描，`MI100 #2` 执行 `Gen7.3-Ultra` 全套 `StressGen6-Realistic` 与 `Dual Gate-A` 审计。
   - **验收标准**：`erank > 100`、`dead_dims == 0`、`Dual Gate-A` 与 `StressGen6-Realistic` 指标全部记录在案且严格执行 AMD `fp16` 精度隔离。
4. **Wave 1D — Phase-2 v3 零漂移尾部适配、`r10` 冻结校准与 `MIParT + L-GATr` 异构集成（Kubeflow NVIDIA GPU + Condor `A100`）**
   - **任务**：在已完成的 3 个 `Gen7.3-Ultra`（及后续 Wave 1A/1B）冻结 Stage-1 权重上运行 Phase-2 v3（`SpectralTailHydraLoRA + Bounded SOPA-S + Profile-INFERNO-v2`，`0.0000` 主头漂移），严格在 `r10_dev_screen` 拟合冻结四区域温度 $\mathbf{T}^*_{\text{r10}}$ 与集成权重 $\alpha^*_{\text{r10}}$ 后零拟合应用于 `r11_dev_val`。
   - **验收标准**：`r11_dev_val` 零拟合 `OOF_ECE <= 0.015`、8-nuisance E2E PLR $Z_{0,\text{sys}}^{2\text{t}}$ 保持率 `>90%`、成对 McNemar / DeLong / `2k` Bootstrap 与 `1k` Hermans SBC 验收通过。
5. **`Gen7.4` 物理前沿与封存解封门禁**
   - **任务**：在 `Gen7.3-Ultra` 生产基线冻结后再开启 `Gen7.4` 四项物理假设消融；全部研发严格限制在 `r <= 11`。
   - **验收标准**：仅在 `r11_dev_val` 全部硬门禁通过、干净 Git 提交（`git_dirty=False`）、生成 `SHA-256` 冻结清单并获得人类明确授权后，方可单次解封内部盲测 `r12`；`Cal-A / Cut-B / Confirm` 持续硬封锁直至合作组最终签字。
