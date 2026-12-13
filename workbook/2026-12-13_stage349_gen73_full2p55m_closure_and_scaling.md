# Stage 349：`Gen7.3` Full-2.55M 规模扩展、Chinchilla IsoFLOP 诊断、7-Model 异构集成与统计物理完全闭合报告

**日期**：2026-12-13  
**代码基线**：主仓 `HEAD=ee44c90`（`feat/stage330-337-gen5-complete`），独立签收文件 `/eos/home-x/xcheng/FASER/Pinpoint/results/gen6/pre_train_audit_signoff.json`（`26/26` `GEN6_CORE_AUDIT_FILES` SHA-256 校验通过）与生产归档 `/eos/home-x/xcheng/FASER/Pinpoint/results/gen6/gen73_prod/gen73_prod_src.tar.gz`  
**数据边界**：严格遵守封存治理铁律（`seal_violations = 0`）。全部 Full-2.55M 训练仅使用 `r00..r09`（10 shards，`2.55M` 事件）；`765k` IsoFLOP 对照仅使用 `r00..r02`（3 shards，`765k` 事件）；温度校准、模型混合权重、校准器超参与 SALLY 线性化均严格冻结在 `r10_dev_screen`（`N=253,000`）；最终全部物理与统计闭合指标均在未见 `r11_dev_val`（`N=252,667`，`r_mod20 == 11` 全数校验）上单次评估；**零读取** `r12/r13/r15/r>=16`。

**核心 300-DPI 图表产物（100% 英文，全部数值由 EOS JSON 直接读取并经视觉核验）**：
- [fig_stage349_full2p55m_scaling_and_ensemble.png](file:///eos/home-x/xcheng/FASER/Pinpoint/results/gen6/gen73_prod/figures/stage349/fig_stage349_full2p55m_scaling_and_ensemble.png)（11 个 Full-2.55M 单模型、Chinchilla IsoFLOP 标度律、ECE/Phase-2 v3 压制及顶点重建总览）
- [fig_stage349_wave8a_stat_closure.png](file:///eos/home-x/xcheng/FASER/Pinpoint/results/gen6/gen73_prod/figures/stage349/fig_stage349_wave8a_stat_closure.png)（Wave 8A 7-Model Honest $Z_0$ 矩阵、Gate 3 SALLY 响应、T2B CCGV 1,000-draw 覆盖率与 Wilks 2,000-toy 零分布）

---

## 阶段目标

在 Stage 348 完成 `Gen7.3-Ultra` 系统加速与 `765k`（`r00..r02`）未见 `r11_dev_val` 15/15 物理突破（单模型 `T@1% = 20.52%`、`T@0.1% = 7.95%`）的基础上，本阶段聚焦五个核心物理与统计问题，并设定明确量化验收目标：

1. **Full-2.55M 数据与异构架构规模化（Wave 2–7）**：将 `MIParT` 与 `Flash-L-GATr` 两套正交几何融合架构扩展至全量 `2.55M`（`r00..r09`，12 epochs）及 `Small`（`~10M`）/ `Medium`（`~20–21.6M`）双容量规格，量化多随机种子方差与跨家族互补增益。
2. **Chinchilla IsoFLOP 归因验证（Wave 6B & Wave 6C）**：在固定 `765k` 训练集上受控比较 `2×` 训练时长（16 epochs，Wave 6B）与 `2×` 模型宽度（Medium `21.58M`，Wave 6C），并与 `3.3×` 数据扩展（`765k -> 2.55M`）对照，明确当前性能瓶颈究竟受限于算力/容量还是样本量。
3. **7-Model 异构集成与 Phase-2 v3 尾部抑制（Wave 7C）**：在冻结 `r10` 校准温度与混合权重下，构建 `4 MIParT-Small + 3 Flash-L-GATr-Small` 7-Model 异构集成，检验 `T@1%`、`T@0.1%`、15-bin `ECE`、顶点精度与 Phase-2 v3 粲强子污染（`Charm_vs_Light_Contam_on_s_tau`）抑制效果。
4. **物理系统误差鲁棒性与零泄漏门禁（Wave 7F）**：在 `Full-2.55M` 旗舰单模型（`MIParT-S s104` Stage-1 与 Phase-2 v3）上执行 `StressGen6` 全套 14 项探测器微扰与 Dual Gate-A（纯可观测量不变性与硅片信息完整性）检验。
5. **端到端统计与物理闭合（Wave 7E & Wave 8A）**：修复未分箱 NSBI 校准器在高尾区的似然比偏差与种子方差（Wave 7E），并在 `7-Model` 异构集成上完成全套 `2 t` 曝光物理闭合（Wave 8A Pass A/B/C）：通过 `Gate 3` SALLY 线性化（均值 $\chi^2/\text{ndof} \le 1.30$）、`T2B` CCGV 1,000-draw 频繁论覆盖率（全 11 置信水平最大误差 $\le 3\%$、`converged == 1.0`、`clamps == 0`）、`Wilks` 2,000-toy 零假设分布检验（KS $p > 0.05$）及 `9/9` 分区域 PV Pull 标定。

---

## 工作内容

1. **Full-2.55M 多架构多尺度训练矩阵（Wave 2–7）**：
   - 在 Kubeflow `NVIDIA RTX PRO 6000 Blackwell 96 GB`（`cu128`）与 HTCondor `H100 NVL 95 GB` / `H200` 上完成全部 **11 个 Full-2.55M（12 epochs）单模型**训练及 `r10_dev_screen` / `r11_dev_val` 标准+扩展评估：`MIParT-Small`（`10,147,407` 参数，seeds `101–104`）、`Flash-L-GATr-Small`（`9,522,435` 参数，seeds `101–104`）、`MIParT-Medium`（`21,579,791` 参数，seeds `101–102`）与 `Flash-L-GATr-Medium`（`20,150,403` 参数，seed `101`）。
2. **Chinchilla IsoFLOP 控变实验（Wave 6B & Wave 6C）**：
   - 在 Kubeflow `AMD MI100 #1` / `#2`（`ROCm fp16`）上严格固定随机种子 `s42` 与 `r00..r02`（`765k`）数据，运行 Wave 6B（`MIParT-Small`，16 epochs，`108,848` 步）与 Wave 6C（`MIParT-Medium`，8 epochs，`54,424` 步），并与 Stage 348 的 `765k` 8-epoch 基线（`s42/s43/s44`）及 Full-2.55M 12-epoch 家族逐项对比。
3. **7-Model 异构 Phase-2 v3 微调与集成评估（Wave 7C）**：
   - 基于 `4 MIParT-Small (s101–s104)` 与 `3 Flash-L-GATr-Small (s101–s103)` 在 `r10` 上冻结分区域温度与模型混合权重（`w_lgatr_logits7_nll = 0.35`、`w_lgatr_stage1_s_tau = 0.40`、`w_lgatr_phase2_s_np = 0.40`），在未见 `r11` 上系统评估单模型、同构集成（`M=4 MIParT`、`M=3 L-GATr`）与 7-Model 异构集成的 Stage-1 与 Phase-2 v3 表现。
4. **`StressGen6` 14 项系统微扰与双 Gate-A 检验（Wave 7F）**：
   - 在 `MIParT-Small s104`（Stage-1 与 Phase-2 v3）上执行全量 `r11` 标称、stride-5 标称、`dig_nominal_nu0`、`stress_realistic_1x`、`stress_extreme_3x` 以及 Birks、e/h、能标、TTS、暗计数与闪烁体串扰单因子 `±1σ` 扫描，并执行 Dual Gate-A 零真值泄漏复验。
5. **未分箱 NSBI 闭合诊断（Wave 7E）与 7-Model 全量统计闭合（Wave 8A Pass A/B/C）**：
   - Wave 7E 在 `3-MIParT (s101–s103)` 上完成 `A0 -> A1 (CARL/UKL) -> A2 (Multi-head cap 9.5) -> A3 (r10-OOF cap 7.5)` 消融并验证 `T2B` CCGV 与 2,000-toy `Wilks`。
   - Wave 8A 在 7-Model 异构集成上经两轮独立逐行审计（R2 0-Critical PASS）修复子集先验优势初始化 `g_max_init = log(alpha_k * top1_factor * neff_b_raw)` 后，在 `H100 NVL`（HTCondor `1614053.0`，总耗时 `7,733.57 s`）完成 Pass A（7-Model 推理缓存与 5 项系统微扰特征提取，`4,266.28 s`）、Pass B（`r10` 冻结 OOF 校准器选择 `A3_w7e_cap6p0`、Binned PLR、Gate 1–4、SALLY Gate 3、5-配置 Honest $Z_0$ 矩阵，`1,212.92 s`）及 Pass C（1,000-draw `6ch+SALLY` 与 `4ch` T2B CCGV、2,000-toy `Wilks` 与概率/顶点 Pull SBC）。

---

## 详细数据

### 1. 全部 11 个已完成 Full-2.55M 单模型在未见 `r11_dev_val`（`N=252,667`）上的完整成绩

全部 11 个模型均训练于 `r00..r09`（`2.55M`，12 epochs），**11/11 通过 `9/9` 分区域 PV Pull 标定**，能量回归中位数全数处于 `[0.990, 1.020]` 区间：

| 家族（参数量） | Seed | `T@1%` (%) | `T@0.1%` (%) | `BA4` | `W184` AUROC | `Contam` ($s_\tau$) | `ECE` raw (OOF cal) | `NLL` | `PV_Z` (mm) | `SV_3D` (mm) | `F30 T@1%` (%) | `F30 PV_medXY` (um) | `InBore BA4` | `SV Pull P68 Z` | Pulls |
| --- | :---: | ---: | ---: | ---: | ---: | ---: | :---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | :---: |
| `MIParT-S` (`10.15M`) | `s101` | 25.48 | 12.22 | 0.6309 | 0.7817 | 0.5611 | 0.0203 (0.0044) | 0.5932 | 4.70 | 17.22 | 31.94 | 808.7 | 0.5207 | 0.933 | `9/9` |
| `MIParT-S` (`10.15M`) | `s102` | 25.40 | 11.85 | 0.6319 | 0.7800 | 0.5635 | 0.0198 (0.0050) | 0.5922 | 4.94 | 17.17 | 32.46 | 773.0 | 0.5265 | 0.951 | `9/9` |
| `MIParT-S` (`10.15M`) | `s103` | 25.41 | 11.89 | 0.6324 | 0.7824 | 0.5615 | 0.0235 (0.0056) | 0.5945 | 5.46 | 17.45 | 31.89 | 775.1 | 0.5274 | 0.955 | `9/9` |
| `MIParT-S` (`10.15M`) | `s104` | 25.39 | 11.75 | 0.6319 | 0.7820 | 0.5613 | 0.0242 (0.0062) | 0.5955 | 4.69 | 17.22 | 31.68 | 756.9 | 0.5280 | 0.943 | `9/9` |
| **`MIParT-S` 均值 (`M=4`)** | — | **25.42** | **11.93** | **0.6318** | **0.7815** | **0.5619** | **0.0220 (0.0053)** | **0.5939** | **4.95** | **17.27** | **31.99** | **778.4** | **0.5257** | **0.946** | **`4/4`** |
| `L-GATr-S` (`9.52M`) | `s101` | 25.22 | 12.10 | 0.6291 | 0.7808 | 0.5619 | 0.0182 (0.0060) | 0.5943 | 5.30 | 17.33 | 30.84 | 774.9 | 0.5224 | 0.943 | `9/9` |
| `L-GATr-S` (`9.52M`) | `s102` | 25.22 | 12.01 | 0.6289 | 0.7773 | 0.5658 | 0.0203 (0.0049) | 0.5957 | 5.06 | 17.36 | 32.25 | 802.3 | 0.5175 | 0.951 | `9/9` |
| `L-GATr-S` (`9.52M`) | `s103` | 25.40 | 12.41 | 0.6304 | 0.7802 | 0.5628 | 0.0227 (0.0060) | 0.5966 | 5.24 | 17.28 | 32.83 | 800.6 | 0.5248 | 0.953 | `9/9` |
| `L-GATr-S` (`9.52M`) | `s104` | 25.02 | 12.40 | 0.6292 | 0.7818 | 0.5618 | 0.0174 (0.0059) | 0.5947 | 5.18 | 17.33 | 31.89 | 749.7 | 0.5241 | 0.951 | `9/9` |
| **`L-GATr-S` 均值 (`M=4`)** | — | **25.22** | **12.23** | **0.6294** | **0.7800** | **0.5631** | **0.0197 (0.0057)** | **0.5953** | **5.20** | **17.33** | **31.95** | **781.9** | **0.5222** | **0.950** | **`4/4`** |
| `MIParT-M` (`21.58M`) | `s101` | 25.11 | 12.54 | 0.6316 | 0.7819 | 0.5611 | 0.0230 (0.0052) | 0.5938 | 4.81 | 17.21 | 31.05 | 798.5 | 0.5259 | 0.948 | `9/9` |
| `MIParT-M` (`21.58M`) | `s102` | 25.18 | 12.36 | 0.6330 | 0.7821 | 0.5606 | 0.0231 (0.0059) | 0.5922 | 5.05 | 17.36 | 31.73 | 742.0 | 0.5282 | 0.967 | `9/9` |
| **`MIParT-M` 均值 (`M=2`)** | — | **25.15** | **12.45** | **0.6323** | **0.7820** | **0.5609** | **0.0231 (0.0056)** | **0.5930** | **4.93** | **17.29** | **31.39** | **770.3** | **0.5271** | **0.958** | **`2/2`** |
| `L-GATr-M` (`20.15M`) | `s101` | 25.20 | 12.11 | 0.6304 | 0.7770 | 0.5616 | 0.0272 (0.0074) | 0.6040 | 5.44 | 17.42 | 31.47 | 825.8 | 0.5247 | 0.967 | `9/9` |

关键结构特征：
- 两个 `Small` 家族呈现清晰的正交互补：`MIParT-S` 在 `T@1%`（`25.42%` vs `25.22%`）、`BA4`（`0.6318` vs `0.6294`）和 `PV_Z`（`4.95 mm` vs `5.20 mm`）占优；`Flash-L-GATr-S` 在极低假阳率 `T@0.1%`（`12.23%` vs `11.93%`）占优。
- 宽度翻倍至 `Medium`（`20.15M–21.58M`）在 `MIParT-M` 上把 `T@0.1%` 进一步推高至 `12.45%`（`s101=12.54%`、`s102=12.36%`）且 `s102` 刷新单模型 `F30 PV_medXY = 742.0 um` 与 `BA4 = 0.6330`，但 `T@1%`（`25.15%`）略低于 `Small`（`25.42%`），说明在 `2.55M` 样本量下 `Small`（`~10M`）已接近容量-样本平衡点。

---

### 2. Chinchilla IsoFLOP 控变实测（Wave 6B 16-Epoch 与 Wave 6C Medium 宽度 vs 3.3× 数据扩展）

在未见 `r11_dev_val`（`N=252,667`）上的严格控变对照（Wave 6B 于 `2026-12-13 22:38:19Z` 以 `0` 错误完成全部标准+扩展评估）：

| 配置（Run ID） | 训练样本 / 轮数 | 参数量 | `T@1%` (%) | 相对 `s42 8ep` | `T@0.1%` (%) | `BA4` | `W184` | `ECE` raw (OOF cal) | `NLL` | `PV_Z` (mm) | `SV_3D` (mm) | `F30 T@1%` (%) | `F30 PV_medXY` (um) | `InBore BA4` | `SV P68 Z` | Pulls |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | :---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | :---: |
| `765k` `MIParT-S` `8ep` `s42` (`gen73_ultra_g7f_s42`) | `765k` / `8 ep` | `10.15M` | 20.52 | 基准 | 7.95 | 0.6068 | 0.7564 | 0.0492 (0.0127) | 0.6788 | 5.48 | 18.06 | 26.50 | 1140.7 | 0.4965 | 0.984 | `9/9` |
| `765k` `MIParT-S` `8ep` 均值 (`M=3: s42/43/44`) | `765k` / `8 ep` | `10.15M` | 20.73 | `+0.21 pp` | 7.95 | 0.6073 | 0.7570 | 0.0491 (0.0124) | 0.6778 | 5.61 | 18.17 | 26.78 | — | — | — | `3/3` |
| **Wave 6B：`765k` `MIParT-S` `16ep` `s42`** (`gen73_prod_amd1_mipart_765k_16ep_s42`) | `765k` / `16 ep` | `10.15M` | **17.28** | **`-3.24 pp`** | **3.32** | 0.5967 | 0.7191 | **0.1396 (0.0322)** | **1.0564** | 5.63 | 18.66 | 22.06 | 1094.9 | 0.4929 | 1.068 | `9/9` |
| **Wave 6C：`765k` `MIParT-M` `8ep` `s42`** (`gen73_prod_amd2_mipart_medium_765k_8ep_s42`) | `765k` / `8 ep` | `21.58M` | **20.02** | **`-0.50 pp`** | **7.35** | 0.6035 | 0.7492 | 0.0682 (0.0124) | 0.7231 | 5.60 | 18.27 | 24.15 | 1050.9 | 0.4931 | 0.997 | `9/9` |
| `2.55M` `MIParT-S` `12ep` 均值 (`M=4: s101–104`) | `2.55M` / `12 ep` | `10.15M` | **25.42** | **`+4.69 pp` (vs `M=3`)** | **11.93** | **0.6318** | **0.7815** | **0.0220 (0.0053)** | **0.5939** | **4.95** | **17.27** | **31.99** | **778.4** | **0.5257** | **0.946** | `4/4` |
| `2.55M` `MIParT-M` `12ep` 均值 (`M=2: s101–102`) | `2.55M` / `12 ep` | `21.58M` | **25.15** | **`+4.42 pp` (vs `M=3`)** | **12.45** | **0.6323** | **0.7820** | **0.0231 (0.0056)** | **0.5930** | **4.93** | **17.29** | **31.39** | **770.3** | **0.5271** | **0.958** | `2/2` |

Wave 6B 扩展指标补充（`r11_dev_val/eval_extended_scorecard.json`）：`eCC E_hat/E_vis = 1.017 (IQR=0.168)`（对比 `s42 8ep` `1.014 (IQR=0.152)`）、`tau E_hat/E_vis = 1.022 (IQR=0.261)`（对比 `1.014 (IQR=0.240)`）、`InBore T@1% = 15.92%`（对比 `19.52%`）。在固定 `765k` 上，`2×` 轮数导致严重过拟合（`NLL +0.3776`、`ECE` 暴涨 `2.8×`、`T@0.1% -4.64 pp`），`2×` 宽度导致轻度过拟合（`T@1% -0.50 pp`、`NLL +0.0443`），而 `3.3×` 样本量带来全部正向跃迁（`T@1% +4.69 pp`、`T@0.1% +3.98 pp`、`F30 PV_medXY` 由 `1140.7 um` 压缩至 `778.4 um`）。

---

### 3. Wave 7C：7-Model 异构集成（`4 MIParT + 3 L-GATr`）与 Phase-2 v3 新纪录

数据来源：`/eos/home-x/xcheng/FASER/Pinpoint/results/gen6/gen73_prod/runs/wave7c_7model_full2p55m_p2_ens/wave7c_7model_full2p55m_p2_and_ensemble_r11.json`（全部校准温度冻结自 `r10_dev_screen`，在未见 `r11_dev_val` 上单次评估）：

| 模型 / 集成 | 阶段 | `T@1%` raw / r10-cal (%) | `T@0.1%` raw / r10-cal (%) | `ECE` raw -> r10-cal | `NLL` r10-cal | `Contam` ($s_\tau$, r10-cal) | `PV_Z` (mm) | `SV_3D` (mm) | Pulls |
| --- | --- | :---: | :---: | :---: | ---: | ---: | ---: | ---: | :---: |
| 7 成员单模型均值 | Stage-1 | 25.37 / 25.39 | 12.03 / 12.04 | 0.0213 -> 0.0057 | 0.5915 | 0.5646 | 5.06 | 17.29 | `7/7` |
| 7 成员单模型均值 | Phase-2 v3 | 25.33 / 25.30 | 11.99 / 12.04 | 0.0213 -> 0.0057 | 0.5915 | **0.5306 (`-3.4 pp`)** | 5.06 | 17.29 | `7/7` |
| `MIParT-S` 同构集成 (`M=4`) | Stage-1 | 26.61 / 26.63 | 12.84 / 12.73 | 0.0166 -> 0.0047 | 0.5762 | 0.5655 | 4.54 | 16.86 | `9/9` |
| `MIParT-S` 同构集成 (`M=4`) | Phase-2 v3 | 26.56 / 26.52 | 12.82 / 12.78 | 0.0166 -> 0.0047 | 0.5762 | **0.5379 (`-2.8 pp`)** | 4.54 | 16.86 | `9/9` |
| `L-GATr-S` 同构集成 (`M=3`) | Stage-1 | 26.20 / 26.16 | 12.80 / 12.85 | 0.0165 -> 0.0043 | 0.5815 | 0.5665 | 4.87 | 17.00 | `9/9` |
| `L-GATr-S` 同构集成 (`M=3`) | Phase-2 v3 | 26.02 / 26.04 | 12.83 / 12.84 | 0.0165 -> 0.0043 | 0.5815 | **0.5280 (`-3.9 pp`)** | 4.87 | 17.00 | `9/9` |
| **7-Model 异构集成 (`4M+3L`)** | **Stage-1** | **26.77 / 26.77** | **13.08 / 12.99** | **0.0151 -> 0.0036** | **0.5748** | 0.5659 | **4.54** | **16.83** | **`9/9`** |
| **7-Model 异构集成 (`4M+3L`)** | **Phase-2 v3** | **26.73 / 26.71** | **12.98 / 12.96** | **0.0151 -> 0.0036** | **0.5748** | **0.5341 (`-3.2 pp`)** | **4.54** | **16.83** | **`9/9`** |

7-Model 异构集成创造历史新高：相对单模型均值提升 `T@1% +1.38 pp`（相对最强家族 `MIParT-S` 均值 `+1.35 pp`）、`T@0.1% +0.95 pp`（原始得分突破 `13.08%`，r10 校准 `12.99%`），`r10` 冻结温度校准将 `15-Bin ECE` 压降至 **`0.0036`**（`4.2×` 改善），`PV_Z` 降至 **`4.54 mm`**、`SV_3D` 降至 **`16.83 mm`**；叠加 Phase-2 v3 仅牺牲 `0.06 pp` `T@1%` 即压降粲强子污染 `-3.2 pp`（`0.5659 -> 0.5341`）。

---

### 4. Wave 7F：`StressGen6` 14 项系统误差微扰与 Dual Gate-A 零泄漏验证

数据来源：`/eos/home-x/xcheng/FASER/Pinpoint/results/gen6/gen73_prod/runs/wave7f_amd2_stress_mipart_s104/stress_s1_and_p2v3_mipart2p55m_s104_r11.json`（测试对象：`MIParT-S Full-2.55M s104` Stage-1 与 Phase-2 v3）：

- **Dual Gate-A（512 事件真值清除与硅片剥离检验）**：
  - Stage-1：`PASS`（`all_finite=True`, `truth_key_rejected=True`, `gate_a1_pure_obs_probs4_max_diff = 3.72e-5`, `gate_a2_si_strip_max_diff = 1.36e-4`）。
  - Phase-2 v3：`PASS`（`all_finite=True`, `truth_key_rejected=True`, `gate_a1_pure_obs_probs4_max_diff = 3.87e-5`, `gate_a2_si_strip_max_diff = 1.30e-4`）。
- **14 项系统误差微扰扫描（stride-5 子集标称 `T@1% = 25.61%`、`BA4 = 0.6322`、`PV_Z = 4.65 mm`）**：

| 微扰场景 | Stage-1 `T@1%` (%) | Stage-1 `T@0.1%` (%) | Stage-1 `PV_Z` (mm) | Stage-1 Pulls | Phase-2 v3 `T@1%` (%) | Phase-2 v3 `W184` | Phase-2 v3 `Contam` |
| --- | ---: | ---: | ---: | :---: | ---: | ---: | ---: |
| `nominal_full` (`N=252,667`) | 25.38 | 11.77 | 4.69 | `9/9` | 25.32 | 0.7881 | 0.5257 |
| `nominal_stride5` | 25.61 | 12.96 | 4.65 | `9/9` | 25.61 | 0.7855 | 0.5282 |
| `dig_nominal_nu0` | 25.63 | 12.87 | 4.65 | `9/9` | 25.63 | 0.7858 | 0.5279 |
| `stress_realistic_1x` | 25.26 (`-0.35 pp`) | 12.63 | 5.29 | `7/9` | 25.09 (`-0.52 pp`) | 0.7868 | 0.5259 |
| `stress_extreme_3x` | 24.93 (`-0.68 pp`) | 12.52 | 5.38 | `7/9` | 25.00 (`-0.61 pp`) | 0.7858 | 0.5266 |
| `birks_p1` / `birks_m1` | 25.43 / 25.02 | 12.78 / 12.28 | 4.66 / 4.67 | `9/9` | 25.46 / 25.07 | 0.7851 / 0.7847 | 0.5288 / 0.5268 |
| `eh_p1` / `eh_m1` | 25.70 / 25.65 | 13.02 / 12.89 | 4.65 / 4.65 | `9/9` | 25.70 / 25.61 | 0.7858 / 0.7858 | 0.5277 / 0.5279 |
| `escale_p1` / `escale_m1` | 25.39 / 25.43 | 12.48 / 13.11 | 4.65 / 4.66 | `9/9` | 25.37 / 25.46 | 0.7853 / 0.7854 | 0.5272 / 0.5285 |
| `tts_p1` / `dark_p1` / `sct_p1` | 25.63 / 25.70 / 25.59 | 12.87 / 12.98 / 12.87 | 4.65 / 4.65 / 4.65 | `9/9` | 25.63 / 25.59 / 25.59 | 0.7858 / 0.7859 / 0.7856 | 0.5279 / 0.5279 / 0.5280 |

全部单因子微扰保持 `9/9` PV Pulls 且最大 `T@1%` 偏移仅 `-0.59 pp`（`birks_m1`）；即便在极端组合 `stress_extreme_3x` 下，Stage-1 与 Phase-2 v3 的 `T@1%` 仍稳定维持在 `24.93%–25.00%`（降幅 `<0.7 pp`），`W184` 稳定在 `0.7858`，粲污染抑制（`0.5266` vs `0.5621`）完全保留；复合几何/噪声微扰（`stress_realistic_1x` / `3x`）将 `PV_Z` 放宽至 `5.29–5.38 mm` 并使 2 个分区域 Pull 轻度越界（`7/9`），构成待由后续系统不确定度传播或领域随机化进一步覆盖的已知响应。

---

### 5. Wave 7E 与 Wave 8A：未分箱 NSBI 闭合诊断与 7-Model Full-2.55M 全量统计闭合

#### 5.1 Wave 7E（`3-MIParT s101–s103` 诊断与校准器消融）
数据来源：`/eos/home-x/xcheng/FASER/Pinpoint/results/gen6/gen73_prod/runs/wave7e_stat_closure_mipart2p55m/stat_closure_diag_and_fix_r11.json`（Preflight 有限差分校验 `fd_c2 = 1.48e-9`, `fd_phys = 2.24e-9`, `fd_carl_ukl = 1.57e-10`, `ccgv_cont = 2.92e-11`）：
- `A0`（基线）：`Gate 1` 最大斜率误差 `0.0699`（FAIL），`Gate 4` CV `0.85%`，`Z0_sys_2t = 1.2858`。
- `A1`（CARL/UKL）与 `A2`（Multi-head `cap=9.5`）：将 `Gate 1` 压至 `0.0432 / 0.0485`（PASS），但因未约束高尾截断导致 `Gate 4` 种子 CV 恶化至 `15.25% / 16.77%`（FAIL）。
- `A3`（`r10`-OOF 选择 `g_max_cap = 7.5`）：同时通过 `Gate 1`（`0.0485`）与 `Gate 4`（CV `0.33%`），`Z0_sys_2t = 1.8630`；Pass C 中 `T2B` 1,000-draw 达成 `max_abs_err = 0.0330`（`cov68=0.704, cov95=0.948, clamps=0`），`Wilks` 2,000-toy `KS p = 0.3191`（PASS）。

#### 5.2 Wave 8A（7-Model Full-2.55M 完整 Pass A/B/C 统计与物理闭合）
数据来源：`/eos/home-x/xcheng/FASER/Pinpoint/results/gen6/gen73_prod/runs/wave8a_7model_full2p55m_closure/wave8a_7model_closure_r11.json`（HTCondor `1614053.0`，`H100 NVL`，总耗时 `7,733.57 s` = Pass A `4,266.28 s` + Pass B `1,212.92 s` + Pass C `2,254.37 s`，`rc=0`，0 错误）：

- **Preflight 解析微积分校验**：`fd_clipped_nll = 6.01e-9`（tested up to `s_L = 37.33`）、`fd_real_dtrue = 1.98e-9`、`fd_carl_ukl = 1.40e-10`、`ccgv_cont = 2.92e-11`。
- **`r10` 冻结校准器选择与 `r11` 消融（`A3_w7e_cap6p0` 当选）**：
  - `A3_w7e_cap6p0`：`Gate 1` 最大斜率误差 **`0.0174`**（$\le 0.05$ PASS）、`Gate 2` 5-进程重叠支撑均值 $\chi^2/\text{ndof} = 2.488$（bulk 9-bin `2.412`）、`Gate 4` 跨模型 `2 t` CV **`4.17%`**（$\le 4.5\%$ PASS）；对照 `A3_w7e_cap7p5` / `B1_regime_tilt` / `B2_si_nonsi` 的 `Gate 4` CV 分别为 `7.01%` / `9.11%` / `6.03%`。
- **Binned PLR 真实 $\nu_\tau$ CC 灵敏度（`2 t` 曝光，7-Model 异构集成）**：
  - `binned_32_wave6`（32 bins）：`Z0_stat = 1.2564`、`Z0_det = 1.1722`、`Z0_rate = 1.1207`、`Z0_sys = 1.0404`、`Z0_stat_bb = 1.1031`、`Z0_sys_bb = 0.9241`。
  - `binned_44_fine_tail_guarded`（38 active bins）：`Z0_stat = 2.2919`、`Z0_det = 2.0178`、`Z0_rate = 2.2430`、`Z0_sys = 1.9756`、`Z0_stat_bb = 2.0413`、`Z0_sys_bb = 1.7500`。
  - `global_11bin_fine_tail`（11 bins）：`Z0_stat = 2.2748`、`Z0_sys = 2.0319`、`Z0_stat_bb = 1.9621`、`Z0_sys_bb = 1.7573`。
- **Gate 3 SALLY 系统误差响应闭合**：
  - **线性 SALLY（旗舰）**：均值 $\chi^2/\text{ndof} =$ **`0.5707`**（验收门槛 $\le 1.30$，**PASS**），最大值 `1.6547`；5 项分系统明细：`escale_birks = 0.6600`、`pix_dark_diff = 0.0034`、`w184_charm_frag = 0.2183`、`tau_pol_va = 0.0334`、`flux_nc_tail = 1.6547`。
  - 二次项对照：`mean = 0.5455`，`max = 2.0439`（单点略超 `2.0`），故锁定线性 SALLY 作为旗舰模型。
- **Honest $Z_0$ 矩阵（`2 t` 曝光，严格区分 Model-Consistent Asimov 与 Real $D_{\text{true}}$ Asimov）**：

| 统计模型配置 | SR / CR 通道 | 物理 / BB 滋扰参数 | Model-Consistent $Z_0$ ($q_0$) | Real $D_{\text{true}}$ $Z_0$ ($q_0$, $\hat{\mu}$) | Real $D_{\text{true}}$ ($\mu=1$) $Z_0$ | $\Delta Z_0$ (Model $-$ Real) | 相对 Binned-32 / Binned-44 |
| --- | :---: | :---: | ---: | ---: | ---: | ---: | :---: |
| `4ch_A0_cap6p0` | `4 / 0` | `10 / 20` | `1.3534` (`1.8317`) | `1.9042` (`3.6261`, `1.339`) | `1.8567` | `-0.5508` | `1.30× / 0.96×` |
| `4ch_selected` (`A3_w7e_cap6p0`) | `4 / 0` | `10 / 20` | `1.4160` (`2.0051`) | `1.9489` (`3.7981`, `1.308`) | `1.9077` | `-0.5329` | `1.36× / 0.99×` |
| `6ch_selected` (`4 SR + 2 CR`) | `4 / 2` | `10 / 22` | `1.4021` (`1.9660`) | `1.9809` (`3.9238`, `1.339`) | `1.9322` | `-0.5787` | `1.35× / 1.00×` |
| **`6ch_SALLY_selected_flagship`** | **`4 / 2`** | **`10 / 22`** | **`1.3884` (`1.9276`)** | **`2.0146` (`4.0588`, `1.381`)** | **`1.9561`** | **`-0.6263`** | **`1.33× / 1.02×`** |
| `6ch_SALLY_unweighted_mean_xcheck` | `4 / 2` | `9 / 22` | `1.1893` (`1.4145`) | `1.9284` (`3.7188`, `1.518`) | `1.8395` | `-0.7391` | `1.14× / 0.98×` |

- **Pass C：1,000-draw T2B CCGV 覆盖率、2,000-toy Wilks 与概率/顶点 Pull SBC**：

| 验证项 | 样本量 / 种子 | 收敛率 / Clamps | 核心闭合指标 | 耗时 (s) | 验收判定 |
| --- | --- | :---: | --- | ---: | :---: |
| **`T2B_flagship_6ch_sally_1000`** | `1,000` / `2026346` | **`1.0000` / `0`** | `max_err = 0.0260` (`<=0.03`), `mean_err = 0.0141`, `cov50 = 0.478`, `cov68 = 0.671`, `cov95 = 0.950`, `mu_hat=0 frac = 0.086` | `958.53` | **PASS** |
| **`T2B_4ch_nosally_1000`** | `1,000` / `2026346` | **`1.0000` / `0`** | `max_err = 0.0190` (`<=0.03`), `mean_err = 0.0099`, `cov50 = 0.493`, `cov68 = 0.696`, `cov95 = 0.948` | `793.22` | **PASS** |
| **`Wilks_flagship_6ch_sally_2000`** | `2,000` / `2026346` | **`1.0000` / —** | `KS_stat = 0.0265`, **`KS p = 0.5209`**, `q0=0 frac = 0.533`, `P(Z>1.645)=0.0425`, `P(Z>2.326)=0.0100`, `P(Z>3.0)=0.0005` | `501.76` | **PASS** |
| **Prob & Pull SBC (`r11`)** | `252,667` | — | `NLL_r10_cal = 0.5748`, `ECE_15bin_r10_cal = 0.0035`, `Brier = 0.3122`, **PV Pulls `9/9` in `[0.85, 1.15]`** (`[0.887, 0.972]`) | — | **PASS** |

---

### 6. 执行命令、作业 ID 与产物路径索引

- **Wave 6B（Kubeflow AMD MI100 #1）**：作业 `job.batch/gen73-kf-w6b-amd1-16ep-s42`（Pod `gen73-kf-w6b-amd1-16ep-s42-tfkwj`，seed `42`），日志 [kf_w6b_amd1_mipart_765k_16ep.log](file:///eos/home-x/xcheng/FASER/Pinpoint/results/gen6/gen73_prod/logs/kf_w6b_amd1_mipart_765k_16ep.log)，结果 [eval_profile.json](file:///eos/home-x/xcheng/FASER/Pinpoint/results/gen6/gen73_prod/runs/gen73_prod_amd1_mipart_765k_16ep_s42/evals/r11_dev_val/eval_profile.json)。
- **Wave 6C（Kubeflow AMD MI100 #2）**：结果 [eval_profile.json](file:///eos/home-x/xcheng/FASER/Pinpoint/results/gen6/gen73_prod/runs/gen73_prod_amd2_mipart_medium_765k_8ep_s42/evals/r11_dev_val/eval_profile.json)。
- **Wave 7C（7-Model 集成）**：结果 [wave7c_7model_full2p55m_p2_and_ensemble_r11.json](file:///eos/home-x/xcheng/FASER/Pinpoint/results/gen6/gen73_prod/runs/wave7c_7model_full2p55m_p2_ens/wave7c_7model_full2p55m_p2_and_ensemble_r11.json)。
- **Wave 7E（3-MIParT 统计诊断）**：结果 [stat_closure_diag_and_fix_r11.json](file:///eos/home-x/xcheng/FASER/Pinpoint/results/gen6/gen73_prod/runs/wave7e_stat_closure_mipart2p55m/stat_closure_diag_and_fix_r11.json)。
- **Wave 7F（StressGen6）**：结果 [stress_s1_and_p2v3_mipart2p55m_s104_r11.json](file:///eos/home-x/xcheng/FASER/Pinpoint/results/gen6/gen73_prod/runs/wave7f_amd2_stress_mipart_s104/stress_s1_and_p2v3_mipart2p55m_s104_r11.json)。
- **Wave 8A（7-Model 完整闭合）**：HTCondor `bigbird20.cern.ch` `1614053.0`（H100 NVL，`seed=2026346`），结果 [wave8a_7model_closure_r11.json](file:///eos/home-x/xcheng/FASER/Pinpoint/results/gen6/gen73_prod/runs/wave8a_7model_full2p55m_closure/wave8a_7model_closure_r11.json)。
- **Stage-349 图表目录**：
  - [fig_stage349_full2p55m_scaling_and_ensemble.png](file:///eos/home-x/xcheng/FASER/Pinpoint/results/gen6/gen73_prod/figures/stage349/fig_stage349_full2p55m_scaling_and_ensemble.png)
  - [fig_stage349_wave8a_stat_closure.png](file:///eos/home-x/xcheng/FASER/Pinpoint/results/gen6/gen73_prod/figures/stage349/fig_stage349_wave8a_stat_closure.png)

---

## 阶段性结论

### 事实（`[Fact]`）

1. **Full-2.55M 数据扩展带来决定性跃迁**：`11/11` Full-2.55M 模型全部收敛并通过 `9/9` PV Pull 验收；`MIParT-Small` 在未见 `r11` 上均值从 `765k` 的 `20.73% / 7.95%` 跃升至 **`25.42% / 11.93%`**（`+4.69 pp / +3.98 pp`），`Front30 PV_medXY` 从 `1,140.7 um` 压缩至 `778.4 um`（最佳单模型 `MIParT-M s102 = 742.0 um`）。
2. **Chinchilla IsoFLOP 证实 `765k` 严格受限于数据量而非训练不足或模型过小**：在相同 `765k` + `s42` 条件下，将训练轮数加倍至 16 epochs（Wave 6B）触发严重过拟合（`T@1%` 跌 `-3.24 pp` 至 `17.28%`，`T@0.1%` 跌 `-4.64 pp` 至 `3.32%`，`NLL` 恶化 `+0.3776` 至 `1.0564`，`ECE` 增至 `0.1396`）；将宽度加倍至 Medium（Wave 6C）轻度退化（`T@1% -0.50 pp` 至 `20.02%`）；唯有扩展至 `2.55M` 才释放全部性能增益。
3. **7-Model 异构集成刷新全部核心物理指标并实现极低校准误差**：`4 MIParT-Small + 3 Flash-L-GATr-Small` 异构集成在未见 `r11` 上达到 **`T@1% = 26.77%`**、**`T@0.1% = 12.99%`（raw `13.08%`）**、**`ECE_r10_cal = 0.0036`**、**`PV_Z = 4.54 mm`**、**`SV_3D = 16.83 mm`** 与 **`9/9` Pulls**；结合 Phase-2 v3 将粲污染压低 `-3.2 pp`（`0.5659 -> 0.5341`）而 `T@1%` 仅变化 `-0.06 pp`。
4. **Wave 7F 证实零真值泄漏与强微扰稳定性**：`MIParT-S s104`（Stage-1 与 Phase-2 v3）双双通过 Dual Gate-A（`<=1.4e-4`），全部单因子探测器系统误差扫描保持 `9/9` Pulls 且 `T@1% >= 25.02%`，极端 `3×` 组合微扰下 `T@1%` 仍维持 `24.93%–25.00%`。
5. **Wave 8A 完成 7-Model Full-2.55M 全量统计闭合**：旗舰 `6ch+SALLY`（`A3_w7e_cap6p0`）在未见 `r11` 上全数通过 **Gate 1（`0.0174`）**、**Gate 3 SALLY 线性化（均值 $\chi^2/\text{ndof} = 0.5707 \le 1.30$）**、**Gate 4（`4.17% <= 4.5%`）**、**1,000-draw T2B CCGV 覆盖率（`conv=1.0, clamps=0, max_err=0.0260 <= 0.03, cov95=0.950`）**、**2,000-toy Wilks 零分布检验（`conv=1.0, KS p=0.5209`）** 以及 **`9/9` PV Pulls**；`2 t` 曝光下 Model-Consistent Asimov 显著度为 **`1.3884σ`**、Real $D_{\text{true}}$ Asimov 显著度为 **`2.0146σ`**（与 44-bin 细尾 Binned PLR `1.9756σ` 高度一致，`1.02×`）。

### 假设（`[Hypothesis]`）

1. **尾部 $Z_0$ 偏差与 `InBore` / 粲背景上限来源**：`Model-Consistent Z0`（`1.3884σ`）与 `Real D_true Z0`（`2.0146σ`）之间 `-0.63σ` 的保守偏移，以及单模型在 `2.55M` 上 `T@1% ≈ 25.4%`、`InBore BA4 ≈ 0.526` 的平台，主要源于：(a) `cap=6.0` 高尾截断对极纯 $\nu_\tau$ 尾部的保守压制；(b) 缺乏显式 $\mu$-孤立度通道与 5-类物理过程显式拆解（区分 $\nu_\mu$ CC 轻强子 vs $\nu_\mu$ CC 粲强子）；(c) 硅片/磁谱仪与量能器交互中仍存在可由物理特征工程与架构升级（`Gen7.4`）挖掘的信息。
2. **复合微扰 `7/9` Pulls 的改善路径**：`stress_realistic_1x` / `3x` 下 2 个分区域 Pull 轻度越界预计可通过在训练期引入轻量级探测器数字化/几何抖动或显式系统不确定度传播加以完全闭合，需后续实验验证。

---

## 下一步计划

1. **Wave 8B `Gen7.4` 隔离 `765k` 消融梯队（进行中）**：
   - 在完全隔离归档 `/eos/home-x/xcheng/FASER/Pinpoint/results/gen6/gen74_dev/gen74_dev_src.tar.gz`（已通过 R2 0-Critical 审计与 `26/26` 签收）上完成四支消融对比：
     - `G74-AB`（`MIParT-S`，Kubeflow `AMD MI100 #2` 运行中）；
     - `G74-AB-LGATr`（`Flash-L-GATr-S`，Kubeflow `RTX 6000 Blackwell` 运行中）；
     - `G74-A`（`MIParT-S` + 统一 10-Class RN-LA 头 + 椭圆回退锚点 + `HGPflow` `InBore` 后部穿透门控 `g_mu_iso`；待用户刷新 Kubeflow OIDC 后立即投放已空闲的 `AMD MI100 #1`，同时作为备份排队于 HTCondor `bigbird20.cern.ch` `1614054.0`）；
     - `G74-B`（`MIParT-S` + 硅片 `w_phys` 解塌缩 / `GN2` 5-类径迹起源 / 固定靶 3D PCA 带符号 $s_{d_0}$ + Magnet-0 `d0_mu_PV` 与 `2.85 X0` 预簇射特征；排队于 HTCondor `1614054.1` 并备选于 Blackwell 空闲后补位）。
   - **晋级验收标准**：在未见 `r11_dev_val` 上相对同预算 `Gen7.3 765k s42`（`T@1%=20.52%`、`T@0.1%=7.95%`、`W184=0.7564`、`Contam=0.5595`、`PV_Z=5.48 mm`、`9/9 Pulls`）取得可复现正向提升且保持 `0` NaN、`9/9` Pulls 与 `OOF_ECE <= 0.015`，方启动 `Gen7.4` 主仓合入审计与 Full-2.55M 扩展。
2. **Wave 7D/7E/8A 封存前终审与 `r12` 解封准备**：
   - 在确认 `Gen7.4` 消融结论并冻结最终候选模型与统计管线前，继续严守 `r12/r13/r15/r>=16` 零读取纪律；任何主仓改动须完成完整回归测试与逐行独立审计后再执行 `git commit`。
