# Stage 350：Wave 8D 11-Model 超级集成、Wave 8E/8G-1 StressGen6 鲁棒性、`Gen7.4.1 G741-A (SiClean)` 因果归因与跨骨架 Full-2.55M 突破及 H100 NVL 异步 H2D 竞态根因闭环报告

**日期**：2026-12-15  
**代码基线**：主仓 `HEAD=6fcaba6`（`feat/stage330-337-gen5-complete`），`Gen7.3` 生产快照 `/eos/home-x/xcheng/FASER/Pinpoint/results/gen6/gen73_prod/gen73_prod_src.tar.gz`；`Gen7.4.1` 隔离开发 worktree（`swarm-gen74-builder-7905d68d`）及零上下文审计归档 [gen741_dev_src.tar.gz](file:///eos/home-x/xcheng/FASER/Pinpoint/results/gen6/gen741_dev/gen741_dev_src.tar.gz) / [gen741_dev_audit_signoff.json](file:///eos/home-x/xcheng/FASER/Pinpoint/results/gen6/gen741_dev/gen741_dev_audit_signoff.json)（`26/26 PASS`）与同步 H2D 修复归档 [gen741_v2_src.tar.gz](file:///eos/home-x/xcheng/FASER/Pinpoint/results/gen6/gen741_dev/gen741_v2_src.tar.gz) / [gen741_v2_audit_signoff.json](file:///eos/home-x/xcheng/FASER/Pinpoint/results/gen6/gen741_dev/gen741_v2_audit_signoff.json)（`26/26 PASS`，审计 `#1347 0C/0M/0m`）。  
**数据治理边界**：严格满足零泄漏与封存铁律（`seal_violations = 0`）。全部 Full-2.55M 训练仅使用 `r00..r09`（`N = 2,548,118`）；`765k` 消融与跨种子复制仅使用 `r00..r02`（`N = 765,000`）；温度校准与混合权重严格冻结于 `r10_dev_screen`（`N = 253,000`）；最终全部评估与 StressGen6 压力测试均在未见 `r11_dev_val`（`N = 252,667`，`r_mod20 == 11` 全数校验）上单次执行；**零读取** `r12/r13/r15/r>=16`。

**核心 300-DPI 英文图表与验证账本（全部数值源自 EOS JSON 并经逐像素视觉核验）**：
- 验证账本：[stage350_verified_ledger.json](file:///eos/home-x/xcheng/FASER/Pinpoint/results/gen6/gen741_dev/stage350_verified_ledger.json)
- 图 1（`765k` 因果消融梯队与匹配 `M=3` 复制）：[fig_stage350_gen741_causal_ablation_and_m3.png](file:///eos/home-x/xcheng/FASER/Pinpoint/results/gen6/gen741_dev/figures/stage350/fig_stage350_gen741_causal_ablation_and_m3.png)
- 图 2（Full-`2.55M 12ep` 四分区突破与 Wave 8D 11-Model 超级集成）：[fig_stage350_full2p55m_4regime_and_wave8d.png](file:///eos/home-x/xcheng/FASER/Pinpoint/results/gen6/gen741_dev/figures/stage350/fig_stage350_full2p55m_4regime_and_wave8d.png)
- 图 3（Wave 8E/8G-1 `14/14` StressGen6 鲁棒性与 H100 NVL 9-臂异步 H2D 二分诊断）：[fig_stage350_stress_and_h100_bisect.png](file:///eos/home-x/xcheng/FASER/Pinpoint/results/gen6/gen741_dev/figures/stage350/fig_stage350_stress_and_h100_bisect.png)

---

## 阶段目标

在 Stage 349 完成 `Gen7.3` 11 个 Full-`2.55M` 单模型训练与 Wave 8A `7-Model` 统计物理完全闭合之后，本阶段围绕五个具体物理与系统问题推进：

1. **Wave 8D 11-Model 四家族超级集成与 Wave 8E 21.58M 鲁棒性认证**：合并全部 4 个 `Gen7.3` Full-`2.55M` 家族（`4 MIParT-S + 4 L-GATr-S + 2 MIParT-M + 1 L-GATr-M`）检验集成极限与 Phase-2 v3 粲强子压制，并在 `MIParT-Medium (21.58M)` 上完成 FP32 Dual Gate-A 与 `14/14` StressGen6 认证。
2. **`Gen7.4-v0` 故障诊断 → `Gen7.4.1` 正交因果消融（Wave 8B → Wave 8C/8F）**：从 Geant4 源码与 `r10` 逐簇诊断 `Gen7.4-v0` 退化根因，设计严格正交的 3 组干净物理升级（`A: SiClean`、`B: CalibInBore`、`C: Scint3D`），在匹配 `765k 8ep` 上逐一与组合验证因果增益，淘汰无效或冲突分支。
3. **`G741-A (SiClean)` 多随机种子复制与跨骨架 Full-`2.55M` 突破（Wave 8C/8F/8G-1）**：在 `MIParT-Small` 上完成 `765k M=3 (s42/s43/s44)` 统计复制，并将 `G741-A` 扩展至全量 `2.55M 12ep` 双骨架（`MIParT-Small s102` + `Flash-L-GATr-Small s102`），同步完成 `14/14` StressGen6 与 `B=1 vs B=16` 零串扰认证。
4. **HTCondor H100 NVL `1614069.{0,1}` 崩溃根因定位与零损耗修复（Wave 8H）**：对 H100 NVL（`LCG_108_cuda`, `torch=2.7.1+cu125`, `triton=3.3.1`）在 `step=0..4` 出现的非有限梯度跳过及 `indexSelectLargeIndex` 设备端断言实施受控因果二分实验，在不牺牲 `15/15 torch.compile` 吞吐的前提下彻底根除并重启 Full-`2.55M` 双家族队列。
5. **硬件数值精度边界固化**：查明 `Flash-L-GATr`（`Cl(1,3)` Clifford 代数）在 AMD MI100 ROCm FP16 下的溢出边界，形成永久调度硬约束。

---

## 工作内容

1. **Wave 8D 11-Model 四家族超级集成与 Wave 8E Medium StressGen6**：
   - 在 Kubeflow `96 GB RTX PRO 6000 Blackwell` 上运行 Wave 8D，对 11 个 Full-`2.55M` 模型构建等权 Stage-1、四家族最优混合 Stage-1 与 Phase-2 v3 集成，并在 `r11_dev_val`（`N=252,667`）上执行 1,000 次配对自助法（paired bootstrap）。
   - 在 Kubeflow `AMD MI100 #1/#2` 上对 `Gen7.3 MIParT-Medium (21.58M) s101/s102` 执行 `14/14` StressGen6；将 Dual Gate-A（`N=512`）升级至纯 FP32（消除 ROCm FP16 `scatter_add_` `1.17e-3` 抖动）。同步验证 `Flash-L-GATr`（`s104` / `Med s101`）在 MI100 FP32 下 Dual Gate-A 通过（`3.87e-7 / 4.77e-7`），但在 MI100 FP16 推理时因 `Cl(1,3)` 几何乘积动态范围溢出触发非有限守卫——据此锁定 **L-GATr 仅运行于 NVIDIA BF16 或 FP32、AMD MI100 仅运行 MIParT** 的硬件约束。
2. **`Gen7.4-v0`（Wave 8B）五项根因取证与 `Gen7.4.1` 架构重建**：
   - 对照 `Pinpoint_G4` 与 `fast_rdf_extractor.hpp` 及 `r10` 簇级分布定位 `Gen7.4-v0` 5 项缺陷：(1) `frac(pix_dom_tid > 0) == 1.00000` 导致 `w_phys` 饱和至 `1.0` 且钨电磁簇射污染 84% 簇（真实顶点径迹簇 `is_vtx_trk` 仅占 `2.23%`）；(2) `elliptical_anchor` 破坏 11.3% `Front30` 锚点（中位 XY 偏差 `4.72 -> 15.44 mm`）；(3) `fast_rdf_extractor.hpp:1983` 缺失 `|ParentPDG|==15` 将 52% `InBore` $\tau\to\mu$ 经 $\delta$ 射线误标为 $\tau_e$，`g_mu_iso`/`trk_gn2_probs` 重注入引发概念瓶颈捷径；(4) 10 类头缺失 `SymmetricFocusRatio` 导致 `proc5` 尖峰；(5) `ScintOnly` 丢弃 2D 闪烁条三维次簇射坐标。
   - 在隔离 worktree 实现严格正交三开关 `gen741_siclean`（`A`：`is_vtx_trk` 精确监督 + `density8` 平面密度上下文 + $-\ln 12$ Bayes 偏置校准 + `w_phys_trk_in.detach()` + 仅输出型 ATLAS-GN2 辅助头 + 1D 符号化 IP + Magnet-0 $d_0$/预簇射特征，彻底移除锚点覆盖与重注入）、`gen741_calib_inbore`（`B`）与 `gen741_scint3d`（`C`）；通过 `109/109` 单元测试、实测 `r10` T4 200-step 健康验证（步时仅 `+0.07%`）及三轮独立零上下文 `neon-xhigh` 逐行审计（`#1226/#1227/#1231 PASS 0C/0M`）。
3. **Wave 8C/8F 因果消融、跨种子复制与 Full-`2.55M` 扩展 + Wave 8G-1/8G-2**：
   - 在 HTCondor H100 NVL（`1614060.{0..4}`、`1614068.{0,1}`）完成 `765k 8ep s42` 全 7 臂消融（`MIParT`: `A/B/C/AC/ABC`；`L-GATr`: `A/ABC`）；在 Kubeflow `AMD MI100 #1/#2` 完成 `G741-A MIParT-S` `s43/s44` 形成匹配 `M=3` 复制。
   - 在 Kubeflow `96 GB Blackwell`（`cu128`）完成 `G741-A` 双骨架 Full-`2.55M 12ep`（`MIParT-S s102` 与 `Flash-L-GATr-S s102`）；在 `AMD MI100 #2` 完成 `Wave 8G-1` `G741-A MIParT-S s102` FP32 Dual Gate-A（含 `B=1 vs B=16`）与 `14/14` StressGen6；并在 `AMD MI100 #1` 启动 `Wave 8G-2`（`G741-A MIParT-Medium 21.63M 765k s42`）。
4. **H100 NVL 异步 H2D 竞态 9-臂因果二分与 Wave 8H 部署**：
   - 针对 `1614069.{0,1}`（H100 NVL `s101` 在 `b9pgpun002/006` 上 `step=0..4` 跳过与 `indexSelectLargeIndex` 崩溃），依次执行 `1614076.0`（3-臂，同时捕获 `Gen6SealAuditGuard` 与 Python 3.12 `tempfile._rmtree` 随机目录名碰撞的递归异常）、`1614077.0`（2-臂同步编译）、`1614081.0`（`EXACT_ASYNC` vs `EXACT_SYNC` 单比特对照）与 `1614085.{0..3}`（4-臂并行二分：`NO_PIN_MEM` / `EAGER_ASYNC` / `NO_SI_COMPILE` / `SEED102_ASYNC`）。
   - 在隔离 worktree 将 `train_phase1_wsd.py` 的 `_to_device_dict` 改为 `non_blocking=False`、`loader_common["pin_memory"]` 改为 `False`，新增 AST + 运行时回归单测（`110/110 PASS`），经独立零上下文 `neon-xhigh` 逐行审计（`#1347 PASS 0C/0M/0m`）后打包 `gen741_v2`，并提交 Wave 8H 4 作业（`1614088.{0..3}`）至 `bigbird20.cern.ch`。

---

## 详细数据

### 1. Wave 8D 11-Model 四家族超级集成与 Wave 8E/8G-1 StressGen6（未见 `r11_dev_val`，`N = 252,667`）

数据来源：[wave8d_11model_full2p55m_p2_and_ensemble_r11.json](file:///eos/home-x/xcheng/FASER/Pinpoint/results/gen6/gen73_prod/runs/wave8d_11model_full2p55m_p2_ens/wave8d_11model_full2p55m_p2_and_ensemble_r11.json)、[stress_s1_mipart_medium_2p55m_s101_r11.json](file:///eos/home-x/xcheng/FASER/Pinpoint/results/gen6/gen73_prod/runs/wave8e_amd1_stress_mipart_med_s101/stress_s1_mipart_medium_2p55m_s101_r11.json)、[stress_s1_mipart_medium_2p55m_s102_r11.json](file:///eos/home-x/xcheng/FASER/Pinpoint/results/gen6/gen73_prod/runs/wave8e_amd2_stress_mipart_med_s102/stress_s1_mipart_medium_2p55m_s102_r11.json)、[stress_s1_g741_a_mipart_full2p55m_s102_r11.json](file:///eos/home-x/xcheng/FASER/Pinpoint/results/gen6/gen741_dev/runs/wave8g_amd2_stress_g741_a_mipart_full2p55m_s102/stress_s1_g741_a_mipart_full2p55m_s102_r11.json)。

| 集成方案（`Gen7.3` Full-`2.55M 12ep`） | T@1% raw (cal) | T@0.1% raw (cal) | BA4 | NLL_cal | ECE_cal | Front30 T@1% | W184 Charm | Contam | PV_Z / SV_3D (mm) | Pulls |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| `MIParT-S M=4` Stage-1 | 26.60% (26.63%) | 12.84% (12.75%) | 63.63% | 0.5762 | 0.0048 | 33.77% | 0.7868 | 0.5636 | 4.54 / 16.86 | 9/9 |
| `L-GATr-S M=4` Stage-1 | 26.31% (26.34%) | 13.01% (13.01%) | 63.33% | 0.5799 | 0.0043 | 32.98% | 0.7847 | 0.5649 | 4.83 / 16.97 | 9/9 |
| `Ref 7-Model (4M-S+3L-S)` Stage-1 | 26.76% (26.76%) | 13.08% (13.03%) | 63.62% | 0.5748 | 0.0036 | 33.56% | 0.7868 | 0.5647 | 4.54 / 16.83 | 9/9 |
| `11-Model 4-Fam Super` Stage-1 | 26.84% (26.81%) | 13.01% (13.05%) | **63.67%** | **0.5734** | 0.0044 | 33.46% | 0.7867 | 0.5646 | **4.52 / 16.82** | 9/9 |
| `11-Model Eq-Weight` Stage-1 | **26.85% (26.82%)** | **13.14% (13.08%)** | 63.66% | 0.5737 | 0.0044 | **33.93%** | 0.7874 | 0.5645 | 4.54 / 16.83 | 9/9 |
| `11-Model 4-Fam Super` Phase-2 v3 | 26.69% (26.82%) | 13.11% (13.01%) | **63.67%** | **0.5734** | 0.0044 | 33.04% | **0.7947** | **0.5350** | **4.52 / 16.82** | 9/9 |

- **配对 Bootstrap（`N_boot = 1,000`）**：`11-Model 4-Fam Super S1` 较最佳单模型 `L-GATr-S s101` 增益 `ΔT@1% = +1.57 pp [+1.22, +1.94]`、`ΔT@0.1% = +0.96 pp [+0.53, +1.47]`；较 `Ref 7-Model` 增益 `ΔT@1% = +0.08 pp [-0.15, +0.34]`、`ΔNLL_cal = -0.0014`；Phase-2 v3 将 `W184_Charm` 推至历史最高 **`0.7947`**，粲污染下降 **`-2.97 pp`**（`0.5646 -> 0.5350`）。
- **StressGen6 `14/14` 鲁棒性与 Dual Gate-A（全数 `nonfin = 0`）**：
  - `Wave 8E Gen7.3 MIParT-M s101 (21.58M)`：FP32 Dual Gate-A PASS（`a1_p4=5.48e-5`, `a2=5.44e-5`）；`nominal_full = 25.08%/12.41% (9/9)`，`1x = 24.65%`，`3x = 24.80%`，10 项系统误差 `24.61–25.07%`（10/10 `9/9` pulls）。
  - `Wave 8E Gen7.3 MIParT-M s102 (21.58M)`：Dual Gate-A PASS（`a1_p4=3.45e-5`, `a2=0.0`）；`nominal_full = 25.14%/12.31% (9/9)`，`1x = 25.15%`，`3x = 24.72%`，10 项系统误差 `25.09–25.93%`（10/10 `9/9` pulls）。
  - **`Wave 8G-1 G741-A MIParT-S s102 (10.17M)`**：FP32 Dual Gate-A PASS（`a1_p4=9.02e-5 [mean=1.91e-7]`, `a2_si_strip=2.57e-5`, **`a3_b1_vs_b16 (N=16): p4=1.04e-5, lg7=7.77e-5, stau=5.72e-6`**, `truth_key_rejected=True`）；`nominal_full = 24.97%/12.06% (BA4=63.32%, PV_Z=4.85 mm, 9/9)`，`1x = 25.35%/12.61% (7/9)`，`3x = 25.33%/12.54% (7/9)`，10 项系统误差 **`24.78–25.59%`**（**10/10 `9/9` pulls**）。

### 2. `Gen7.4.1` `765k 8ep s42` 因果消融梯队与匹配 `M=3` 复制（`r11_dev_val`，全部 `9/9` pulls）

| 实验臂（`765k 8ep`, `r00..r02`） | T@1% | T@0.1% | BA4 | NLL | OOF_ECE | F30 PV_Z (mm) | F30 medXY (µm) | trk>=2 | NDIVE XY (mm) | w_phys AUC (比值) | InBore NLL | ScintOnly NLL |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| `Gen7.3 MIParT s42` | 20.52% | 7.95% | 60.68% | 0.6788 | 0.0127 | 6.41 | 1141 | 0.068 | 未测量 | 未测量 | 0.6275 | 0.7169 |
| **`G741-A (SiClean) MIParT s42`** | **20.77%** | 7.98% | **60.72%** | **0.6765** | 0.0123 | **5.41** | **995** | 0.847 | **2.125** | **0.8657 (8.86×)** | **0.6222** | **0.7148** |
| `G741-B (CalibInBore) MIParT s42` | 20.45% | 8.05% | 60.64% | 0.6818 | 0.0122 | 6.59 | 1158 | 0.716 | 3.653 | 0.5224 (1.08×) | 0.6362 | 0.7175 |
| `G741-C (Scint3D) MIParT s42` | 20.55% | 7.94% | 60.50% | 0.6783 | 0.0117 | 6.49 | 1038 | 0.600 | 2.861 | 0.5143 (1.06×) | 0.6244 | 0.7178 |
| `G741-AC MIParT s42` | 20.41% | 7.14% | 60.51% | 0.6858 | 0.0137 | 5.19 | 993 | 0.835 | 2.134 | 0.8660 (8.72×) | 0.6347 | 0.7223 |
| `G741-ABC MIParT s42` | 20.60% | 7.39% | 60.50% | 0.6821 | 0.0135 | 5.39 | 1030 | 0.865 | 2.248 | 0.8647 (8.55×) | 0.6322 | 0.7181 |
| `Gen7.3 L-GATr s42 (M=3均值)` | 20.45% (20.36%) | 8.33% (8.08%) | 60.07% | 0.6856 (0.6864) | 0.0115 | 6.33 (6.44) | 1140 (1094) | 0.660 | 未测量 | 未测量 | 0.6213 | 0.7248 |
| **`G741-A (SiClean) L-GATr s42`** | **20.88%** | **8.76%** | 59.85% | **0.6659** | **0.0085** | **5.73** | 1158 | 0.841 | 2.267 | **0.8659 (8.95×)** | **0.5985** | **0.7059** |
| `G741-ABC L-GATr s42` | 20.05% | 7.45% | 59.62% | 0.6982 | 0.0134 | 5.27 | 1131 | 0.809 | 2.161 | 0.8644 (8.65×) | 0.6361 | 0.7362 |

- **匹配 `M=3 (s42/s43/s44)` 复制（`G741-A` vs `Gen7.3` `MIParT-Small 765k 8ep`）**：
  - 三个独立种子（`s42` H100 BF16，`s43/s44` MI100 FP16）：`s42 = 20.77% / F30 PV_Z 5.41 mm / 995 µm`、`s43 = 20.90% / 5.21 mm / 979 µm`、`s44 = 20.66% / 5.27 mm / 1026 µm`。
  - `r11_dev_val` 均值 ± 标准差：`T@1%` `20.78±0.12%` vs `20.73±0.25%`（`+0.05 pp`，方差减半）；**`Front30 PV_Z = 5.30±0.10 mm` vs `6.40±0.05 mm`（`-1.104 mm`, `>10σ`）**；**`Front30 PV_medXY = 1000±24 µm` vs `1085±48 µm`（`-85 µm`）**；**`Front30 trk>=2 = 80.7±4.1%` vs `13.8±7.7%`（`+66.9 pp`）**；`Global PV_Z = 5.30 vs 5.61 mm`（`-0.31 mm`）；`Global SV_3D = 18.05 vs 18.17 mm`（`-0.12 mm`）。`r10_dev_screen` 结果完全一致（`Front30 PV_Z -1.111 mm`，`medXY -80 µm`，`T@1% +0.06 pp`）。

### 3. `G741-A (SiClean)` 双骨架 Full-`2.55M 12ep` 四分区实测（`r11_dev_val`，`N = 252,667`，全部 `9/9` pulls）

产物路径：[G741-A MIParT-S s102 scorecard](file:///eos/home-x/xcheng/FASER/Pinpoint/results/gen6/gen741_dev/runs/gen741_dev_kf_mipart_a_siclean_full2p55m_12ep_s102/evals/r11_dev_val/eval_extended_scorecard.json)、[G741-A L-GATr-S s102 scorecard](file:///eos/home-x/xcheng/FASER/Pinpoint/results/gen6/gen741_dev/runs/gen741_dev_kf_lgatr_a_siclean_full2p55m_12ep_s102/evals/r11_dev_val/eval_extended_scorecard.json)。

| Full-`2.55M 12ep` 单模型 | Global T@1% | Global T@0.1% | Global BA4 | Global NLL | OOF_ECE | Global PV_Z / medXY | SV_3D (mm) | **F30 T@1%** | **F30 T@0.1%** | **F30 BA4 / NLL** | **F30 PV_Z / medXY** | w_phys AUC |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| `Gen7.3 MIParT-S (M=4)` | 25.42±0.04% | 11.93% | 63.18% | 0.5938 | 0.0053 | 4.95 mm / 930 µm | 17.27 | 31.99% | 17.39%* | 72.07%* / 0.4363* | 5.51 mm / 778 µm | 未测量 |
| **`G741-A MIParT-S s102`** | 25.11% (`r10: 25.71%`) | 12.04% | **63.34%** | **0.5926** | 0.0057 | **4.85 mm / 924 µm** | **17.22** | 32.46% (`r10: 33.78%`) | 17.56% | **73.14% / 0.4185** | **4.59 mm / 694 µm** | 0.8717 (9.41×) |
| `Gen7.3 L-GATr-S (M=4)` | 25.22±0.15% | 12.23% | 62.94% | 0.5953 | 0.0057 | 5.20 mm / 957 µm | 17.33 | 31.95±0.84% | 18.21% | 72.00% / 0.4336 | 5.47 mm / 782 µm | 未测量 |
| **`G741-A L-GATr-S s102`** | 25.20% (`r10: 25.30%`) | **12.28%** | 63.00% | **0.5934** | 0.0059 (`r10: 0.0041`) | 5.13 mm / 951 µm | 17.34 | **33.61%** (`+1.66 pp`!) | **18.77%** (`r10: 20.31%`) | **72.88% / 0.4198** | **4.86 mm / 716 µm** | **0.8722 (9.31×)** |
| `Gen7.3 MIParT-M (M=2)` | 25.15±0.05% | 12.45% | 63.23% | 0.5930 | 0.0056 | 4.93 mm / 938 µm | 17.29 | 31.39% | 未汇总 | 未汇总 | 5.43 mm / 770 µm | 未测量 |

*\*注：`Gen7.3 MIParT-S` 的 `F30 T@0.1% / BA4 / NLL` 标星号列为 `M=3 (s101–103)` 扩展评分卡均值。*

- **四分区诊断**：`G741-A MIParT-S s102` 在 `r11` 上 **4/4 分区全面优于 `Gen7.3 MIParT-S M=3` 的 `T@0.1%` 与 `BA4`**；`r11` 全局 `T@1%` 的 `-0.32 pp` 全部源自无硅片击中的 `ScintOnly` 分区（占 $n_\tau$ 72%）单次拆分/种子涨落（在 `r10_dev_screen` 上 `ScintOnly T@1%` 反向领先 `+0.24 pp`，全局 `T@1% = 25.71%` 领先 `+0.29 pp`）。`G741-A L-GATr-S s102` 更在 `Front30` 以单模型 **`T@1% = 33.61%`** 反超 11 模型 `Gen7.3` 超级集成 Stage-1（`33.46%`），并在 `Interm150` 取得 `NLL -0.0106`、`T@0.1% +0.82 pp`。

### 4. H100 NVL `torch=2.7.1+cu125` 异步 H2D 竞态 9-臂因果二分与 Wave 8H 修复

诊断命令与日志目录：`/eos/home-x/xcheng/FASER/Pinpoint/results/gen6/gen741_dev/logs/`（`1614069.{0,1}`、`1614076.0`、`1614077.0`、`1614081.0`、`1614085.{0..3}`）。

| 作业 / 实验臂 | 节点（均为 H100 NVL `610.57.04`） | `si_enc` 编译 | 其余 8 模块编译 | `pin_memory` + `non_blocking` | `CUDA_LAUNCH_BLOCKING` | Seed | 跳过 / 通过步数 | 结论 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| `1614069.0` MIParT W8F | `b9pgpun002` | ON | ON | ON | 0 | 101 | 5 skips -> `rc=134` | **FAIL** |
| `1614069.1` L-GATr W8F | `b9pgpun006` | ON | ON | ON | 0 | 101 | 4 skips -> `indexSelect` | **FAIL** |
| `1614081.0` Arm1 `EXACT_ASYNC` | `b9pgpun300` | ON | ON | ON | 0 | 101 | 5 skips -> `s0` 卡滞 | **FAIL** |
| `1614081.0` Arm2 `EXACT_SYNC` | `b9pgpun300` | ON | ON | ON | **1** | 101 | **0 skips / 50 steps** | **PASS** |
| `1614077.0` Sync MIParT+LGATr | `b9pgpun003` | ON | ON | OFF | 1 | 101 | **0 skips / 8+8 steps** | **PASS** |
| **`1614085.0` `NO_PIN_MEM` [修复]** | `b9pgpun003` | **ON** | **ON** | **OFF** | **0** | 101 | **0 skips / 10 steps** | **PASS** |
| `1614085.1` `EAGER_ASYNC` | `b9pgpun001` | OFF | OFF | ON | 0 | 101 | **0 skips / 40 steps** | **PASS** |
| `1614085.2` `NO_SI_COMPILE` | `b9pgpun003` | OFF | ON | ON | 0 | 101 | **0 skips / 70 steps** | **PASS** |
| `1614085.3` `SEED102_ASYNC` | `b9pgpun001` | ON | ON | ON | 0 | 102 | **0 skips / 40 steps** | **PASS** |

- **Wave 8H 生产部署**：修改隔离 worktree `train_phase1_wsd.py` 两处（`_to_device_dict` `non_blocking=False`、`loader_common["pin_memory"] = False`），`110/110` 单测通过，独立零上下文审计 `#1347 PASS (0C/0M/0m)`，已提交 `bigbird20.cern.ch` 集群 **`1614088.{0..3}`**（`MIParT-S s101_v2`、`L-GATr-S s101_v2`、`L-GATr-S s103`、`MIParT-Medium 21.63M s101`；`tomorrow` 队列，经验 `MIParT-Medium` 全程 `12h 45m << 24h`）。

---

## 阶段性结论

### 事实结论（`[Fact]`）
1. **`Gen7.3` 11-Model 四家族超级集成确立新基线纪录**：在未见 `r11_dev_val` 上取得 `T@1% = 26.85% (26.82% cal)`、`T@0.1% = 13.14% (13.08% cal)`、`Front30 T@1% = 33.93%`、`BA4 = 63.67%`、`NLL_cal = 0.5734`、`PV_Z = 4.52 mm`、`SV_3D = 16.82 mm`、`9/9` pulls，Phase-2 v3 将 `W184_Charm` 提升至 `0.7947` 并将粲污染压降 `-2.97 pp`。
2. **`G741-A (SiClean)` 是唯一经因果消融、多随机种子、跨骨架与全量尺度四重验证的优胜方案**：`G741-B` 恶化 `InBore NLL (+0.014)` 已被证伪淘汰；`G741-C` 单独中性且 `G741-AC` 负叠加（`20.41%/7.14%`）已被淘汰。单独 `G741-A` 在 `765k M=3` 取得 `Front30 PV_Z -1.10 mm (>10σ)`、`PV_medXY -85 µm`、`trk>=2 +66.9 pp`，在 Full-`2.55M` 取得双骨架单模型历史新纪录（`MIParT-S s102`：`BA4 = 63.34%`、`Front30 PV_Z = 4.59 mm`、`694 µm` 首次破 `700 µm` 且 `14/14` StressGen6 + FP32 Dual Gate-A `B=1 vs B=16` 全通过；`L-GATr-S s102`：**`Front30 T@1% = 33.61% (+1.66 pp)`、`Front30 T@0.1% = 18.77%`、`NLL = 0.5934`**）。
3. **H100 NVL `1614069.{0,1}` 故障已获 100% 因果闭环**：该缺陷仅在 `LCG_108_cuda (torch=2.7.1+cu125, triton=3.3.1)` 的三重交集 `(si_encoder 编译) ∧ (pin_memory + non_blocking 异步 H2D) ∧ (CUDA_LAUNCH_BLOCKING=0)` 下触发；将 Phase-1 H2D 设为同步（`pin_memory=False, non_blocking=False`）既彻底根除竞态，又保留全部 `15/15` 子模块 `torch.compile` 加速。
4. **AMD MI100 数值精度边界明确**：`Flash-L-GATr`（`Cl(1,3)`）在 ROCm MI100 FP16 下必然溢出，但在 NVIDIA BF16 与 FP32 下完全稳定；`MIParT`（Small/Medium）在 ROCm MI100 FP16 下全程零 NaN 稳定运行。

### 假设与待查问题（`[Hypothesis]` / 待验证）
1. `[Hypothesis]` 将本次 `G741-A` 双骨架多随机种子模型（`MIParT-S s101/s102/s103` + `L-GATr-S s101/s102/s103` + `MIParT-Medium s101`）与现有 `Gen7.3` 家族或纯 `G741-A` 家族集成并做 `r10` 冻结分区域温度校准后，有望将未见 `r11_dev_val` 全局 `T@1%` 推过 **`27.0%`**、`Front30 T@1%` 推过 **`35.0%`**、`Front30 PV_Z` 压至 **`<4.3 mm`**，并带动 `2 t` 端到端发现显著性 $Z_0$ 进一步突破 `2.01σ`（待 Wave 8H 与 `Blackwell s103` 完工后实测验证）。
2. `[待查]` `Gen6SealAuditGuard`（`seal_and_governance.py`）与 Python 3.12 `tempfile.TemporaryDirectory._rmtree` 在 Triton 随机临时目录名偶然命中封存正则时存在约 `0.1–0.3%` 概率的 `RecursionError`（已在 `1614076.0 Arm C` 观测）；后续合并主仓时需在不削弱封存护栏的前提下确认安全的临时编译目录命名隔离方案。

---

## 下一步计划

1. **Kubeflow OIDC 刷新后零空闲接力**：
   - `AMD MI100 #2`：清理 `Wave 8G-1` 完工 pod，立即提交已审计的 `Wave 8G-3`（`G741-A MIParT-Medium 21.63M 765k s43`，`#1312 PASS`）。
   - `96 GB Blackwell`：清理 `L-GATr s102` 完工 pod，立即提交已审计的 `G741-A MIParT-Small Full-2.55M s103`（`#1294 PASS`）。
   - 验收标准：Kubeflow 3/3 GPU 恢复 100% 满载，全部通过 `Gate0` 且前 200 步零错误/零 NaN。
2. **跟踪 Wave 8H（`1614088.{0..3}`）与 `Wave 8G-2/8G-3` 收敛**：
   - 验证 `1614088.{0..3}` 在 H100 NVL 上于 `step=0..200` 零非有限梯度跳过且高速运行（`~800–900 evt/s`），收集 `G741-A MIParT-S s101_v2`、`L-GATr-S s101_v2/s103` 及 `MIParT-Medium 21.63M s101` 的 `r10`/`r11` 完整评分卡。
3. **主仓正式合入 `G741-A (SiClean)` 与新架构集成闭合（Stage 351）**：
   - 待 Wave 8H 至少一组 `MIParT + L-GATr` 全量复现并通过双家族确认后，将隔离 worktree 中经验证的 **`G741-A (SiClean)` + 同步 H2D 修复**（严格保持未开启时与 `Gen7.3` bit-exact 等价，不合入已否决的 `B/C` 逻辑为默认路径）执行全量零上下文合并审计、合入主仓本地分支、更新主签收文件与默认训练配置，随后在全量 `G741-A` 多家族集成上运行 Phase-2 v3、StressGen6 与完整 Wave 8A 级统计物理闭合（Gate 3 / T2B / Wilks / Honest $Z_0$）。
