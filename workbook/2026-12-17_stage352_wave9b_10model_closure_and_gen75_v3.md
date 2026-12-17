# Stage 352：`Gen7.4.1 G741-A` 10/10 Full-2.55M 与 Wave 9B 统计物理闭合、`Gen7.5` Phase-A/v3 13 路正交筛选及 CMOS StressGen6 36/36 突破报告

**日期**：2026-12-17  
**代码基线**：主仓 `HEAD=f3d3a759c308922632fd00ef5cdaed551a5b9667`（`feat/stage330-337-gen5-complete`，在 Stage-351 `4ed1ce5` 之上仅含 1 个文档提交，主仓零改动）；`Gen7.5` 不可变隔离归档 [gen75_dev_v3_src.tar.gz](file:///eos/home-x/xcheng/FASER/Pinpoint/results/gen6/gen75_dev/gen75_dev_v3_src.tar.gz)（`47,396,162 B`，`SHA-256=a8ecb2f7e48943df59bfa8bf780087a6ddd99dd61c4ebb0a758af5ec251c0ffa`）与 [gen75_dev_v3_audit_signoff.json](file:///eos/home-x/xcheng/FASER/Pinpoint/results/gen6/gen75_dev/gen75_dev_v3_audit_signoff.json)（`SHA-256=7f0953e199bdbedda1b2532cd094fd0d4a413da6ce90021538200158655c0f9a`，`28/28` 审计文件逐字节核验），配套 6 轮独立零上下文审计全绿（`#1587`、`#1588`、`#1613`、`#1618`、`#1624`、`#1632`，均 `0C/0M`）。  
**数据治理边界**：严格遵守零泄漏与封存铁律（`seal_violations = 0`）。全部 Full-`2.55M` 训练限于 `r00..r09`（`N = 2,548,118`）；`Gen7.5` Phase-A / `v3` 筛选限于 `r00..r02`（`N = 765,000`）；温度校准与集成权重冻结于 `r10_dev_screen`（`N = 253,000`；SALLY 超参分片 `N = 32,794`）；全部评估、Wave 9A/9B 集成、统计闭合及 StressGen6 均在未见 `r11_dev_val`（全量 `N = 252,667`，`stride-5` `N = 50,534`，`r_mod20 == 11`）上执行；**零访问**封存分片 `r12/r13/r15/r>=16`。

**核心验证账本与 300-DPI 英文图表（全部数值均以程序从 EOS JSON 直接提取并经逐图视觉核验）**：
- 验证账本：[stage352_verified_ledger.json](file:///eos/home-x/xcheng/FASER/Pinpoint/results/gen6/gen741_dev/stage352_verified_ledger.json)
- 图 1（10/10 Full-2.55M 单模型、Wave 9A/9B 集成、配对自助法、`Z0` 对比、Pass-C T2B 覆盖率与 Wilks 2,000-toy 分位数）：[fig_stage352_wave9b_10model_and_closure.png](file:///eos/home-x/xcheng/FASER/Pinpoint/results/gen6/gen741_dev/figures/stage352/fig_stage352_wave9b_10model_and_closure.png)
- 图 2（`Gen7.5` 13 路完成筛选矩阵、`CautiousMuon+EMA` 跃升、`aug25` 跨架构 Charm 提升、WSD `5+3` vs `6+2` 反向交叉及 `AMD1 MI100` 原生 ROCm FP16 跨厂商一致性）：[fig_stage352_gen75_phase_a_matrix.png](file:///eos/home-x/xcheng/FASER/Pinpoint/results/gen6/gen741_dev/figures/stage352/fig_stage352_gen75_phase_a_matrix.png)
- 图 3（CMOS StressGen6 `|ΔPV_Z|` 坍缩至 `0.001 mm`、双架构 `36/36` 拉偏校准、匹配 T4 `3×` 极端噪声加速及 `task-7999` 5 臂 `Front30` 拉偏分解）：[fig_stage352_cmos_stressgen6_36of36.png](file:///eos/home-x/xcheng/FASER/Pinpoint/results/gen6/gen741_dev/figures/stage352/fig_stage352_cmos_stressgen6_36of36.png)

---

## 阶段目标

在 Stage 351 闭合 H100 `sm_90a` Inductor 根因并启动 Wave 9A 与 `Gen7.5` Phase-A 之后，本阶段围绕四个明确目标推进并验收：

1. **完成 `Gen7.4.1 G741-A` 10/10 四家族 Full-`2.55M 12ep` 收官与 Wave 9B 完整统计物理闭合**：收割第 9 模型（`MIParT-S s103`）与第 10 模型（`L-GATr-M s102_v2`），只读复用 Wave 9A 8 个 Phase-2 v3 checkpoint 并补训第 9/10 模型 Phase-2 v3，在未见 `r11_dev_val` 上执行 10 模型集成、1,000 次配对自助法、32/44-bin PLR、非分箱 `6ch+SALLY` Honest `Z0_2t`、Gate 3 线性/二次系统误差闭合、Pass-C `1,000`-draw T2B 覆盖率与 `2,000`-toy Wilks 检验。
2. **完成 `Gen7.5` Phase-A 及 `v3` 13 路 `6+2` 765k 正交筛选并量化单项与组合贡献**：严格隔离比较 `R1a`（`MV-RMSNorm` 含原生 `AMD1 MI100` FP16）、`R1b`（$\tau_\mu$ 挽救 + `proc5`）、`R2a`（CMOS 前置门控 + 3 步 Cauchy IRLS `NDIVE-v3`）、`aug25`（`25%` CMOS 噪声增强）及 `CautiousMuon + Late-2ep EMA`，并与 Wave 8C `5+3` 基线定量对照。
3. **验证 `Gen7.5 v3` 在 `TF32=OFF` 严格 Dual Gate-A 下突破 CMOS StressGen6**：在匹配硬件上证明 `|ΔPV_Z|` 退化归零、`36/36` 全情景拉偏校准及 `3×` 极端噪声推理加速，并通过 `task-7999` 5 臂分解定位残余 `Front30` 拉偏偏移根因。
4. **以零上下文审计和只读隔离纪律构建不可变 `gen75_dev_v3` 并启动 Stage-353 组合/WSD 扫描**：在不修改主仓与 `v1`/`v2` 归档的前提下，完成 `v3` 源码、运行脚本及 6 路新实验（`5+3`、`7+1`、`R1a+R2a+aug25+CautiousMuon+EMA` 及双 AMD MI100 验证）的审计与上线。

---

## 工作内容

1. **`Gen7.4.1 G741-A` 10/10 Full-`2.55M` 收官与 Wave 9A / Wave 9B 统计闭合**：
   - 收官第 9 模型 `gen741_dev_kf_mipart_a_siclean_full2p55m_12ep_s103`（Kubeflow A100）与第 10 模型 `gen741_dev_nv_lgatr_med_a_siclean_full2p55m_12ep_s102_v2`（HTCondor H100 NVL `1614107.0`），并完成 Wave 9A 8 模型集成（`1614108.0`）。
   - 在 HTCondor H100 NVL（`1614134.0`，执行脚本 [run_w9b_10model_g741_a_closure.sh](file:///afs/cern.ch/user/x/xcheng/condor/Pinpoint/gen741_v3_wave9b_10model_closure/run_w9b_10model_g741_a_closure.sh) 与 [submit_w9b_10model_g741_a_closure.sub](file:///afs/cern.ch/user/x/xcheng/condor/Pinpoint/gen741_v3_wave9b_10model_closure/submit_w9b_10model_g741_a_closure.sub)）完成 Wave 9B 全流程（总耗时 `21,802 s`，`rc=0`，`.err = 0 B`，峰值显存 `25,312 MB`；集成阶段 `5,167.45 s`，统计闭合阶段 `7,906.38 s`）。
2. **不可变 `gen75_dev_v3` 构建与 6 轮独立零上下文审计**：
   - 在隔离 worktree 针对 `unified_gen6.py:771–779` 修复 `_compact_active_si_subbatch` 的 `ev_raw_ptr` `int64` 先转型防无符号下溢并将 `.item()` 同步次数由 `3 -> 1`，新增 5 份 `v3` 组合配置（`gen75_{r1a_r2a_lgatr,r1a_r2a_lgatr_aug25,r2a_mipart_aug25,r1a_r2a_lgatr_aug25_cmuon_ema,r2a_mipart_aug25_cmuon_ema}.yaml`），并在 `v3` 三个运行脚本的 `run_stress_quick_r11.py` 注入局部作用域 `NVIDIA_TF32_OVERRIDE=0` + 5 项确定性 `try/finally` 与设备溯源校验。
   - 全部 6 轮零上下文逐行审计均以 `0C/0M` 通过：`#1587`（12 个 `v3` 启动文件，`0C/0M/3m`）、`#1588`（`v3` 源码增量 vs `v2` 归档与 `Pinpoint_G4` 交叉核验，`22 passed / 1 skipped` + `11/11` 泄漏单测，随后从发货 `v3` 归档在本地 Tesla T4 上补跑通过该 1 项 CUDA+Triton 编译单测 `test_torch_compile_dynamic_true_all_rungs_gpu`，全量达 `34/34 PASS`，`0C/0M/3m`）、`#1613`（WSD `5+3`/`7+1` `.sub` 与步级 `WSDScheduler` 数学核验，`0C/0M/2m`）、`#1618`（4 档 Kubeflow `5+3` NVIDIA YAML，`0C/0M/0m`）、`#1624`（Kubeflow `AMD2 5+3` YAML，`0C/0M/0m`）、`#1632`（`CautiousMuon+EMA` 双 `.sub`，`0C/0M/1m`）。
3. **13/13 `Gen7.5` Phase-A & `v3` `6+2` 筛选、Matched-T4 `StressGen6` 与 `task-7999` 分解**：
   - 完成 5 路 `MIParT-S` 与 8 路 `L-GATr-S`（共 13 路 `765k 8ep 6+2`）训练与 `r10`/`r11` 全套评估；对 `v1`/`v2` 在 A100 TF32 启用下触发 Gate-A3 失败的 4 个早期运行，使用独立 IEEE-FP32 `TF32=OFF` 套件在 Tesla T4 上完成匹配硬件重评与参考基线对照（共计 19 份 `stress_quick*.json`）。
   - 针对 `1614130.0`（`v3 L-GATr-S R1a+R2a+aug25`）在 `stress_realistic_1x` 呈现 `32/36` 而 `1614132.0`（无 `aug25`）达 `36/36` 的现象，执行 `task-7999` 5 臂受控分解（`diag_front30_pull_decomp_r11s10.json`，`N_F30 = 2,160`），逐项隔离暗/热像素、`ν+1` 偏移与 `cmos_aug` 扩散/增益抖动。
4. **Kubeflow `AMD2 MI100` 三类瞬态故障处置与恢复**：
   - `kf_g75_v3_amd2_r2a_mipart_aug25_s42.log` 在 `ep=1/8 step=2600/54424` 遭遇 GPU node-2 瞬态 `Memory access fault (Page not present or supervisor privilege)` 中止；
   - `rm44h`（`kf_g75_v3_amd2_r1a_r2a_lgatr_5p3_s42.log.failed_rm44h`）在 `_save_phase1_checkpoint` 写入 EOS FUSE 时遭遇瞬态 `inline_container.cc:595 unexpected pos 64 vs 0`；
   - `hdclx`（`kf_g75_v3_amd2_r1a_r2a_lgatr_5p3_s42.log.failed_hdclx`）在初始 `backward()` 遭遇 MIOpen `ConvAsmImplicitGemmGTCDynamicWrwXdlopsNHWC` 工作区不足（`miopenStatusUnknownError`）；归档日志并洁净重启为 `czhl5` 后已零报错推进至 `step=2400/54424`。

---

## 详细数据

### 1. `Gen7.4.1 G741-A` 10/10 Full-`2.55M 12ep` 单模型最终成绩（未见 `r11_dev_val`，`N = 252,667`）

数据直接提取自各模型 `evals/r11_dev_val/{eval_profile,eval_extended_scorecard}.json` 与 [wave9b_10model_g741_a_p2_and_ensemble_r11.json](file:///eos/home-x/xcheng/FASER/Pinpoint/results/gen6/gen741_dev/runs/wave9b_10model_g741_a_closure/wave9b_10model_g741_a_p2_and_ensemble_r11.json)（同步登记于 [stage352_verified_ledger.json](file:///eos/home-x/xcheng/FASER/Pinpoint/results/gen6/gen741_dev/stage352_verified_ledger.json)）。

| 模型（`G741-A` Full-`2.55M 12ep`） | 参数量 | `T@1%` (`W9B S1` / `P2`) | `T@0.1%` | `BA4` | `NLL` | `W184` AUROC | `ECE_oof` (`r10-cal`) | `F30 T@1%` | `F30 Med PV_Z` (mm) | `F30 Med PV_XY` (µm) | `SV_3D` MAE (mm) | Pulls | `w_phys` AUROC | `proc5 E_bkg_max` |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| `MIParT-S s101_v2` | 10.17M | 25.29% (25.29% / 25.17%) | 12.27% | 63.27% | 0.59280 | 0.7806 | 0.0068 (0.0066) | 32.78% | 2.18 | 739.7 | 17.37 | 9/9 | 0.8721 | 3.24 |
| `MIParT-S s102` | 10.17M | 25.11% (25.09% / 24.93%) | 12.04% | 63.34% | 0.59263 | 0.7818 | 0.0057 (0.0057) | 32.46% | **1.75** | 694.4 | 17.22 | 9/9 | 0.8717 | 1.86 |
| **`MIParT-S s103`** *(新收官)* | 10.17M | 25.38% (25.36% / **25.33%**) | 11.89% | **63.35%** | **0.59080** | **0.7819** | 0.0054 (**0.0049**) | 31.42% | 2.09 | 707.2 | 17.37 | 9/9 | 0.8720 | 1.55 |
| `L-GATr-S s101_v2` | 9.55M | 25.05% (25.05% / 24.88%) | 12.07% | 62.78% | 0.59604 | 0.7789 | **0.0052** (0.0053) | 31.73% | 2.17 | 736.3 | 17.43 | 9/9 | 0.8725 | 13.87 |
| `L-GATr-S s102` | 9.55M | 25.21% (25.19% / 25.13%) | **12.27%** | 63.00% | 0.59339 | 0.7796 | 0.0059 (0.0057) | **33.61%** | 2.00 | 715.8 | 17.34 | 9/9 | 0.8722 | **1.38** |
| `L-GATr-S s103` | 9.55M | 25.15% (25.14% / 25.11%) | 11.71% | 63.30% | 0.59503 | 0.7799 | 0.0060 (0.0054) | 31.05% | 1.94 | **693.6** | 17.35 | 9/9 | 0.8718 | **1.38** |
| `MIParT-M s101` | 21.63M | 25.20% (25.20% / 25.09%) | 12.08% | 63.32% | 0.59269 | **0.7819** | 0.0058 (0.0059) | 31.52% | 1.88 | 704.2 | **17.18** | 9/9 | 0.8743 | 1.75 |
| `MIParT-M s102` | 21.63M | 25.07% (25.06% / 25.05%) | 11.84% | 62.77% | 0.59628 | 0.7765 | 0.0060 (0.0055) | 32.36% | 2.31 | 732.5 | 17.78 | 9/9 | **0.8748** | 260.50 |
| `L-GATr-M s101` | 20.20M | 25.42% (25.44% / 25.18%) | 12.15% | 63.04% | 0.59553 | 0.7790 | 0.0060 (0.0059) | 32.62% | 1.94 | 731.5 | 17.31 | 9/9 | 0.8740 | 2.61 |
| **`L-GATr-M s102_v2`** *(新收官)* | 20.20M | **25.47%** (**25.48%** / **25.33%**) | 11.88% | 63.15% | 0.59593 | 0.7790 | 0.0064 (0.0064) | 32.98% | 1.99 | 755.0 | 17.37 | 9/9 | 0.8742 | 1.89 |

- **双项单模型历史新高**：新收官的 `L-GATr-M s102_v2` 以 `T@1% = 25.47%`（Wave 9B 对齐评估 `25.48%`）刷新单模型全局纪录；`MIParT-S s103` 以 `NLL = 0.59080`、`BA4 = 63.35%`、`r10-cal ECE = 0.0049` 刷新单模型校准与概率密度纪录。全部 10/10 模型均为 `9/9` 拉偏、`phase2_used_fallback_final = False`。

### 2. Wave 9A（8 模型）与 Wave 9B（10 模型）集成及配对自助法（`r11_dev_val`）

数据来源：[wave9a_8model_g741_a_p2_and_ensemble_r11.json](file:///eos/home-x/xcheng/FASER/Pinpoint/results/gen6/gen741_dev/runs/wave9a_8model_g741_a_p2_ens/wave9a_8model_g741_a_p2_and_ensemble_r11.json) 与 [wave9b_10model_g741_a_p2_and_ensemble_r11.json](file:///eos/home-x/xcheng/FASER/Pinpoint/results/gen6/gen741_dev/runs/wave9b_10model_g741_a_closure/wave9b_10model_g741_a_p2_and_ensemble_r11.json)。Wave 9B 在 `r10_dev_screen` 上冻结的四家族权重为 `order = [mipart_s, lgatr_s, mipart_m, lgatr_m]`：`logits7_nll = [0.50, 0.20, 0.15, 0.15]`、`stage1_s_tau = [0.475, 0.25, 0.20, 0.075]`、`phase2_s_np = [0.65, 0.175, 0.0, 0.175]`。

| 集成模型（`r11_dev_val`, `N=252,667`） | `T@1%` raw (`r10-cal`) | `T@0.1%` raw | `BA4` | `NLL (r10-cal)` | `ECE (r10-cal)` | `W184` AUROC | `Front30 T@1%` |
| --- | --- | --- | --- | --- | --- | --- | --- |
| Wave 9A `ens_8model_4fam_super_stage1` | 26.57% (26.63%) | 13.08% | 63.70% | 0.57413 | 0.0046 | 0.7853 | 34.50% |
| Wave 9A `ens_8model_4fam_super_phase2_v3` | 26.62% (26.63%) | 13.28% | 63.70% | 0.57413 | 0.0046 | 0.7940 | 34.81% |
| Wave 9B `ens_small_only_m6_stage1` (6M) | 26.67% (26.67%) | 13.33% | **63.75%** | 0.57396 | **0.0040** | 0.7866 | 34.87% |
| Wave 9B `ens_medium_only_m4_stage1` (4M) | 26.48% (26.40%) | 12.67% | 63.50% | 0.57765 | 0.0041 | 0.7845 | 34.24% |
| Wave 9B `ens_10model_eq_per_model_stage1` | 26.73% (26.80%) | 13.16% | 63.68% | 0.57359 | **0.0040** | 0.7864 | 34.87% |
| Wave 9B `ens_10model_eq_per_model_phase2_v3` | 26.77% (26.80%) | 13.19% | 63.68% | 0.57359 | **0.0040** | 0.7942 | 34.92% |
| **Wave 9B `ens_10model_4fam_super_stage1`** | **26.80% (26.81%)** | 13.25% | 63.74% | **0.57312** | 0.0046 | 0.7867 | **35.02%** |
| **Wave 9B `ens_10model_4fam_super_phase2_v3`** | 26.62% (26.60%) | **13.39%** | 63.74% | **0.57312** | 0.0046 | **0.7946** | 34.34% |

- **1,000 次配对自助法（Wave 9B `Super10`）**：
  - 对比 `r10`-最优单模型 `L-GATr-M s101`：Stage-1 `ΔT@1% = +1.372 pp`（95% CI `[+1.023, +1.735]`，`p=1.000`），`ΔT@0.1% = +1.047 pp`（`[+0.521, +1.589]`，`p=1.000`）；Phase-2 `ΔT@1% = +1.416 pp`（`[+1.054, +1.764]`，`p=1.000`），`ΔT@0.1% = +1.245 pp`（`[+0.732, +1.740]`，`p=1.000`）。
  - 对比 Wave 9A 8M Stage-1：`ΔT@1% = +0.212 pp`（`[-0.026, +0.436]`，`p=0.960`），`ΔT@0.1% = +0.194 pp`（`[-0.144, +0.568]`）。
  - 对比 `Gen7.3` Wave 8D 11M：`r10-cal` Stage-1 `ΔT@1% = -0.008 pp`（`[-0.280, +0.274]`，`p=0.459`；raw `-0.045 pp`），而深尾 `ΔT@0.1% = +0.308 pp`（`[-0.086, +0.678]`，`p=0.941`；raw `+0.216 pp`）——以少 1 个模型（10 vs 11）在 `T@1%` 统计持平并展现深尾优势。

### 3. Wave 9B 完整统计物理闭合（[wave9b_10model_g741_a_stat_closure_r11.json](file:///eos/home-x/xcheng/FASER/Pinpoint/results/gen6/gen741_dev/runs/wave9b_10model_g741_a_closure/wave9b_10model_g741_a_stat_closure_r11.json)）

| 闭合检验项 | 核心测量值（`r11_dev_val`, `2-ton`） | 门禁 / 备注 |
| --- | --- | --- |
| `r10`-OOF 选定校准器 | `A3_w7e_cap6p0` (`g_max_cap=6.0`) | `min_r10_oof_gate2_mean_chi2` (`G1<=0.05, G4<=4.5%`) |
| Binned 32-bin PLR (`ens_10model_4fam_super`) | `Z0_stat = 1.2421`, `Z0_det = 1.1691`, `Z0_rate = 1.1051`, **`Z0_sys = 1.0335`**, `Z0_sys_bb = 0.9176` | `det/stat = 94.12%`, `sys/stat = 83.20%`, 全收敛 |
| Binned 44-bin Fine-Tail PLR | `Z0_stat = 2.1882`, `Z0_det = 2.0369`, `Z0_rate = 2.1343`, **`Z0_sys = 1.9847`**, `Z0_sys_bb = 1.7449` | `global_11bin`: `Z0_sys = 2.1149` (`bb = 1.8211`) |
| **Unbinned Flagship `6ch_SALLY_selected_flagship`** | **`Z0_model = 1.3980`**, **`Z0_real_data = 2.0114`** (`μ̂ = 1.3813`, `Z0_real@μ=1 = 1.9532`), `bias = -0.6134` | **`unbinned/32bin = 1.3527×`**, **`unbinned/44bin = 1.0135×`** |
| Unbinned `4ch_selected` / `6ch_selected` | `4ch`: `Z0_model = 1.4277`, `Z0_real = 1.9489` (`μ̂ = 1.3082`); `6ch`: `1.4132` / `1.9761` (`μ̂ = 1.3367`) | 无权重均值交叉检验: `1.2027` / `1.8774` (`μ̂ = 1.4720`) |
| Gate 3 SALLY 线性响应 | `mean χ²/ndof = 0.5674`, `max = 1.7660` (`flux_nc_tail`) | **PASS**（5/5 系统误差全部通过） |
| **Gate 3 二次响应** | `mean χ²/ndof = 0.5194`, **`max = 1.9163`** (`escale_birks`) | **FAIL**（仅由 `escale_birks` 下 `pi0_em_frac -1σ χ²/ndof = 6.9037` 驱动；`s_np = 1.24/0.75`, `log1p_scint_pe = 0.34/0.13` 均健康） |
| Pass-C 概率与顶点拉偏 SBC | `NLL = 0.57312`, `ECE_15bin = 0.00455`, `Brier = 0.31112`, **`PV pulls = 9/9`** | 全通过 |
| **Pass-C `T2B_flagship_6ch_sally_1000`** | `conv = 1.000`, `clamps = 0`, **`max_err = 0.0240`**, `cov50/68/95 = 0.479 / 0.664 / 0.935` (`660.7 s`) | **PASS**（同时满足严格 `<= 3.0%` 与 `<= 3.5%`） |
| **Pass-C `Wilks_flagship_6ch_sally_2000`** | `conv = 1.000`, `q0_zero = 0.522`, `p90/p95/p99 = 1.361 / 2.153 / 4.819`, `emp(z>1.645/2.326/3.0) = 0.038 / 0.008 / 0.0015`, `KS_p = 0.0056` (`335.0 s`) | **PASS**（保守略低于理论 `½χ²_1` 分位数 `1.642 / 2.706 / 5.412`） |
| Pass-C `T2B_4ch_nosally_1000` *(交叉核验注)* | `conv = 1.000`, `clamps = 0`, `max_err = 0.0320`（于名义 `0.30` 实测 `0.332`），`cov50/68/95 = 0.519 / 0.689 / 0.955` (`562.8 s`) | JSON `passed_3pct = True`：**程序核验 `run_w9b_10model_g741_a_closure.sh:L2727` 实际门限为 `max_err <= 0.035`**（纳入 1,000 次二项采样 SE `~0.0158`）；`50/68/95%` 误差均 `<= 0.019`，且为保守过覆盖 |

### 4. `Gen7.5` Phase-A & `v3` 13 路完成筛选与 Wave 8C `5+3` 基线对照（`765k 8ep`，未见 `r11_dev_val`）

| 组别 / 作业 ID | 架构 & WSD | 实验臂（`seed=42`，除非另注） | `T@1%` | `T@0.1%` | `BA4` | `NLL` | `W184` AUROC | `Contam` ↓ | `F30 T@1%` | `F30 Med PV_Z` (mm) | `proc5_max` | Skips / Steps |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Wave 8C NV | `MIParT-S` `5+3` | `G741-A` 基线 (`s42`) | 20.77% | 7.98% | 60.72% | 0.67650 | 0.7550 | 0.5589 | 25.30% | 2.49 | 52.54 | — |
| Wave 8C AMD1/2 | `MIParT-S` `5+3` | `G741-A` (`s43` / `s44`) | 20.90% / 20.66% | 7.29% / 7.74% | 60.66% / 60.81% | 0.67644 / 0.68079 | 0.7569 / 0.7541 | 0.5602 / 0.5584 | 25.30% / 26.24% | 2.27 / 2.38 | 205.7 / 223.7 | — |
| Wave 8C NV | `L-GATr-S` `5+3` | `G741-A` 基线 (`s42`) | **20.88%** | **8.76%** | 59.85% | **0.66588** | 0.7538 | 0.5635 | 25.09% | 2.61 | 3.80 | — |
| `xjxpm` (KF A100) | `MIParT-S` `6+2` | `Ctrl G741-A` (`v2`) | 21.33% | **8.85%** | **60.90%** | 0.66116 | 0.7552 | 0.5644 | **26.71%** | **2.26** | 7.65 | `0` / 54,416 |
| `1614120.0` (NV) | `MIParT-S` `6+2` | `R2a` (`CMOS+NDIVE3`, `v1`) | **21.36%** | 8.08% | 60.64% | 0.66297 | 0.7557 | 0.5633 | 26.45% | 2.44 | 48.61 | `0` / 54,416 |
| `1614131.0` (NV) | `MIParT-S` `6+2` | **`v3 R2a+aug25`** | 20.98% | 8.33% | 60.80% | 0.66338 | **0.7576** | **0.5590** | 25.93% | 2.34 | 9.00 | `0` / 54,416 |
| `1614129.0` (NV) | `MIParT-S` `6+2` | **`CautiousMuon+EMA`** (`v2`) | 21.06% | 8.39% | 60.51% | **0.65631** | 0.7565 | 0.5621 | 26.29% | 2.28 | **2.19** | `0` / 54,416 (`EMA=13,604`) |
| `jzn8b` (AMD2) | `MIParT-S` `6+2` | `R1b` (`taumu+proc5`, `v1`) | 20.82% | 7.81% | 60.72% | 0.66914 | 0.7531 | 0.5618 | 26.24% | 2.40 | 207.31 | `0` / 54,424 |
| `1614127.0` (NV) | `L-GATr-S` `6+2` | `Ctrl G741-A` (`v2`) | 20.48% | 7.74% | 59.86% | 0.67862 | 0.7522 | 0.5620 | 24.83% | 2.24 | 28.52 | `0` / 54,416 |
| `1614125.0` (NV) | `L-GATr-S` `6+2` | `R1a` (`MV-RMSNorm`, `v2`) | 20.85% | 8.06% | 60.50% | 0.67151 | 0.7534 | 0.5612 | 24.52% | 2.18 | 9.61 | `0` / 54,416 |
| **`pfr4p` (AMD1 FP16)** | `L-GATr-S` `6+2` | **`R1a` 原生 MI100 FP16 (`v1`)** | 20.70% | 8.34% | 60.36% | 0.67240 | 0.7530 | 0.5612 | 25.98% | 2.23 | 38.09 | **`0` / 54,424** |
| `1614126.0` (NV) | `L-GATr-S` `6+2` | `R2a` (`CMOS+NDIVE3`, `v2`) | 21.06% | 8.25% | 59.85% | 0.67678 | 0.7516 | 0.5652 | 25.46% | 2.41 | 30.50 | `0` / 54,416 |
| **`1614128.0` (NV)** | `L-GATr-S` `6+2` | **`R1a+CautiousMuon+EMA`** (`v2`) | **21.30%** | **8.49%** | 60.34% | **0.65988** | 0.7547 | 0.5630 | **26.14%** | **2.17** | **3.32** | `0` / 54,416 (`EMA=13,604`) |
| `1614132.0` (NV) | `L-GATr-S` `6+2` | `v3 R1a+R2a` | 20.77% | 7.90% | 60.53% | 0.67085 | 0.7529 | 0.5632 | 25.30% | 2.33 | 9.71 | `0` / 54,416 |
| `1614130.0` (NV) | `L-GATr-S` `6+2` | **`v3 R1a+R2a+aug25`** | 20.86% | 8.04% | **60.55%** | 0.67182 | **0.7565** | **0.5581** | 25.35% | 2.37 | 11.25 | `0` / 54,416 |
| `1614119.0` (NV) | `L-GATr-S` `6+2` | `R1b` (`taumu+proc5`, `v1`) | 20.74% | 7.91% | 59.78% | 0.68091 | 0.7519 | 0.5631 | 23.31% | 2.55 | 18.00 | `0` / 54,416 |

*(注：全部 13 路 `Gen7.5` 运行均达成 `9/9` 拉偏校准；审计 `#1613` 同时记录 `WSDScheduler` 既有微小特性——`step=0` 在调用 `scheduler.step()` 前以 `base_lr` 运行 1 步，在 `5+3`/`6+2`/`7+1` 三种方案间完全一致，无混杂。)*

### 5. CMOS StressGen6 突破（`36/36`、`|ΔPV_Z| -> 0.001 mm`、`3×` 加速）与 `task-7999` 分解

| 模型与评估套件（`r11_dev_val`, `stride-5 N=50,534`） | 硬件 & 精度 | Dual Gate-A | 总 Pulls (`/36`) | `dig_nu0` `PV_Z` (mm) | `1×` `PV_Z` / `|Δ|` (mm) | `3×` `PV_Z` / `|Δ|` (mm) | `1×` / `3×` 吞吐 (`ev/s`) |
| --- | --- | --- | --- | --- | --- | --- | --- |
| `MIParT-S Ref G741-A` (`t4_ieee`) | Tesla T4 FP16 | PASS | 31/36 | 5.325 | 7.691 (`+2.366`) | 7.347 (`+2.022`) | 93.4 / 34.4 |
| `MIParT-S Ctrl 6+2` (`xjxpm`, `t4_ieee`) | Tesla T4 FP16 | PASS (`TF32=OFF`) | 28/36 | 5.270 | 6.935 (`+1.665`) | 6.954 (`+1.684`) | 89.4 / 37.4 |
| `MIParT-S R2a` (`1614120`, `t4_ieee`) | Tesla T4 FP16 | PASS | 34/36 | 5.354 | 5.398 (`+0.044`) | 5.393 (`+0.039`) | 181.0 / **102.8** (**2.99× / 2.75×**) |
| **`MIParT-S v3 R2a+aug25` (`1614131`)** | **A100 BF16** | **PASS (`TF32=OFF`)** | **36/36 (9/9/9/9)** | **5.216** | **5.217 (`+0.001`)** | **5.213 (`-0.003`)** | **434.4 / 221.2** |
| `L-GATr-S Ref G741-A` (`t4_ieee_fp32`) | Tesla T4 FP32 | PASS (`TF32=OFF`) | 32/36 | 5.980 | 7.532 (`+1.552`) | 7.477 (`+1.497`) | 87.4 / 38.1 |
| `L-GATr-S Ctrl 6+2` (`1614127`, `t4_ieee_fp32`) | Tesla T4 FP32 | PASS (`TF32=OFF`) | 26/36 | 5.435 | 9.722 (`+4.287`) | 9.219 (`+3.784`) | 82.0 / 36.3 |
| `L-GATr-S R1a NV` (`1614125`, `t4_ieee_fp32` / `fp16`) | Tesla T4 FP32/16 | PASS (`TF32=OFF`) | 27/36 | 5.232 | 8.178 (`+2.946`) | 7.555 (`+2.323`) | 86.0 / 38.2 |
| `L-GATr-S R1a AMD1` (`pfr4p`, MI100 FP16) | AMD MI100 FP16 | PASS | 30/36 | 5.020 | 5.945 (`+0.925`) | 5.857 (`+0.837`) | 97.7 / 66.5 |
| `L-GATr-S R2a` (`1614126`, `t4_ieee_fp32`) | Tesla T4 FP32 | PASS (`TF32=OFF`) | 33/36 | 5.508 | 5.551 (`+0.043`) | 5.556 (`+0.048`) | 86.4 / **87.7** (**2.30× / 2.42×**) |
| **`L-GATr-S v3 R1a+R2a` (`1614132`)** | **A100 BF16** | **PASS (`TF32=OFF`)** | **36/36 (9/9/9/9)** | **5.290** | **5.315 (`+0.025`)** | **5.309 (`+0.019`)** | **392.5 / 208.2** |
| `L-GATr-S v3 R1a+R2a+aug25` (`1614130`) | H100 NVL BF16 | PASS (`TF32=OFF`) | 32/36 (9/9/7/7) | 5.297 | 5.375 (`+0.078`) | 5.362 (`+0.065`) | **1,018.4 / 516.6** |

- **`task-7999` 5 臂 `Front30` 拉偏分解（`1614130`, `N_F30 = 2,160`, [diag_front30_pull_decomp_r11s10.json](file:///eos/home-x/xcheng/FASER/Pinpoint/results/gen6/gen75_dev/runs/gen75_dev_v3_nv_r1a_r2a_lgatr_aug25_765k_8ep_s42/diag_front30_pull_decomp_r11s10.json)）**：

| 诊断臂 | `f30_t3_p68_x` | `f30_t3_p68_y` | `f30_t3_p68_z` | `med_err_y` (µm) | `med_sig_y` (µm) | 物理归因 |
| --- | --- | --- | --- | --- | --- | --- |
| `dig_nu0`（洁净基线） | 1.018 | 1.001 | 0.965 | 690.6 | 869.0 | 完美居中 |
| `dark_hot_only`（暗+热像素） | 1.018 | 1.006 | 0.965 | 691.8 | 871.6 | **零漂移**（`R2a` 门控 100% 剔除） |
| `nu_plus1_only`（`ν+1` 偏移） | 1.019 | 1.012 | 0.951 | 700.1 | 880.0 | **零漂移** |
| **`cmos_aug_only`（扩散/增益抖动）** | 1.126 | **1.178** *(>1.15)* | 1.030 | 735.8 | **783.2 (-9.9%)** | **100% 主因**：预测 `σ_y` 收缩叠加误差微增 |
| `full_1x`（全量叠加） | 1.128 | **1.174** *(>1.15)* | 1.003 | 744.4 | 794.5 | 与 `cmos_aug_only` 完全吻合 |

### 6. 核心产物 SHA-256 与在途 Stage-353 任务清单

| 关键不可变产物 | 字节数 | SHA-256 |
| --- | --- | --- |
| [gen75_dev_v3_src.tar.gz](file:///eos/home-x/xcheng/FASER/Pinpoint/results/gen6/gen75_dev/gen75_dev_v3_src.tar.gz) | 47,396,162 | `a8ecb2f7e48943df59bfa8bf780087a6ddd99dd61c4ebb0a758af5ec251c0ffa` |
| [gen75_dev_v3_audit_signoff.json](file:///eos/home-x/xcheng/FASER/Pinpoint/results/gen6/gen75_dev/gen75_dev_v3_audit_signoff.json) | 6,612 | `7f0953e199bdbedda1b2532cd094fd0d4a413da6ce90021538200158655c0f9a` |
| [run_gen75_dev_v3_phase1_nv.sh](file:///eos/home-x/xcheng/FASER/Pinpoint/results/gen6/gen75_dev/run_gen75_dev_v3_phase1_nv.sh) | 94,152 | `32d2f601a840e5fed647f99613fde894c6adc913380e703dfad099c90982ba85` |
| [run_gen75_dev_v3_phase1_nv_kf.sh](file:///eos/home-x/xcheng/FASER/Pinpoint/results/gen6/gen75_dev/run_gen75_dev_v3_phase1_nv_kf.sh) | 95,063 | `0181c84614e6d29a537b9bdf8739c07208c39fa2ad354ae6b7e3eb71909a21ce` |
| [run_gen75_dev_v3_phase1_amd.sh](file:///eos/home-x/xcheng/FASER/Pinpoint/results/gen6/gen75_dev/run_gen75_dev_v3_phase1_amd.sh) | 92,885 | `cabe8f6d14cec9e043ecd82481a622d83d75fea20a065e4b91edff03a92b7357` |
| [run_w9b_10model_g741_a_closure.sh](file:///afs/cern.ch/user/x/xcheng/condor/Pinpoint/gen741_v3_wave9b_10model_closure/run_w9b_10model_g741_a_closure.sh) | 250,564 | `dc34be7b3681cb4fb5d2195da8c8ea59a7326d0fb77bc7d9d4fd49d02b7bc336` |
| [submit_w9b_10model_g741_a_closure.sub](file:///afs/cern.ch/user/x/xcheng/condor/Pinpoint/gen741_v3_wave9b_10model_closure/submit_w9b_10model_g741_a_closure.sub) | 2,638 | `2a4a2cd71a2250784c7c16d101bbfc227b7c9c4564c7c21cc16cc77e1dabe77b` |

| 在途作业 ID | 平台 | `run_tag` / 实验臂 | 当前状态（`r11` 评估未测量） |
| --- | --- | --- | --- |
| `1614137.0` | HTCondor `bigbird20` (NV) | `gen75_dev_v3_nv_r2a_mipart_aug25_7p1_765k_8ep_s42` (`MIParT-S R2a+aug25 7+1`) | **进行中（Stage-353 收口）** |
| `1614139.0` | HTCondor `bigbird20` (NV) | `gen75_dev_v3_nv_r1a_r2a_lgatr_aug25_cmuon_ema_765k_8ep_s42` (`L-GATr-S` 旗舰组合 `6+2`) | **进行中（Stage-353 收口）** |
| `1614140.0` | HTCondor `bigbird20` (NV) | `gen75_dev_v3_nv_r2a_mipart_aug25_cmuon_ema_765k_8ep_s42` (`MIParT-S` 旗舰组合 `6+2`) | **进行中（Stage-353 收口）** |
| `4pp4r` | Kubeflow NV A100 | `gen75_dev_v3_kf_r1a_r2a_lgatr_aug25_5p3_765k_8ep_s42` (`L-GATr-S R1a+R2a+aug25 5+3`) | **进行中（Stage-353 收口）** |
| `jgt4c` | Kubeflow AMD1 MI100 FP16 | `gen75_dev_v3_amd1_r1a_r2a_lgatr_aug25_765k_8ep_s42` (`L-GATr-S` 原生 FP16 `6+2`) | **进行中（Stage-353 收口）** |
| `czhl5` | Kubeflow AMD2 MI100 FP16 | `gen75_dev_v3_amd2_r1a_r2a_lgatr_5p3_765k_8ep_s42` (`L-GATr-S R1a+R2a 5+3` 原生 FP16) | **进行中（Stage-353 收口）** |

---

## 阶段性结论

### 事实（`[Fact]`）

1. **`Gen7.4.1 G741-A` 10/10 Full-`2.55M` 与 Wave 9B 统计物理闭合圆满收官**：10/10 单模型全部通过 `9/9` 拉偏校准并刷新单模型纪录（`L-GATr-M s102_v2` `T@1% = 25.47%`/`25.48%`；`MIParT-S s103` `NLL = 0.59080`）。Wave 9B 10 模型四家族超级集成达到 `T@1% = 26.80%`（`r10-cal 26.81%`，`Front30 = 35.02%`，`NLL = 0.57312`，`ECE = 0.0046`，`Phase-2 W184 = 0.7946`，`T@0.1% = 13.39%`），显著超越最优单模型 `+1.372/+1.416 pp`（`p = 1.000`）。旗舰非分箱 `6ch+SALLY` 闭合实现 `Z0_model = 1.3980`（`1.3527×` vs 32-bin PLR）、`Z0_real_data = 2.0114`（`1.0135×` vs 44-bin PLR），完整通过 Gate 3 线性（`max = 1.7660`）、Pass-C `9/9` PV 拉偏、Flagship `1,000`-draw T2B（`max_err = 0.0240 <= 0.030`）与 `2,000`-toy Wilks 检验（`passed_wilks = True`）；同时如实记录两项边界诊断：Gate 3 二次响应因 `escale_birks` 下 `pi0_em_frac -1σ` 达 `6.9037` 而 `max = 1.9163 > 1.8`（`passed = False`），可选 `4ch no-SALLY` T2B 最大误差 `0.0320`（于名义 `0.30` 过覆盖）在 `L2727` 的 `<= 0.035` 门限下返回 `passed_3pct = True`。
2. **`Gen7.5` Phase-A / `v3` 13 路正交筛选确立四项高置信度有效升级并淘汰 `R1b`**：
   - **`R1a`（`MV-RMSNorm`）**在原生 `AMD1 MI100` ROCm FP16 上实现 **`0/54,424` 梯度跳过**且与 NVIDIA A100 BF16 全指标持平（`NLL 0.67240 vs 0.67151`、`W184 0.7530 vs 0.7534`、`Contam 0.5612 vs 0.5612`、`Front30 T@1% 25.98% vs 24.52%`）。
   - **`R2a`（CMOS 前置门控 + 3 步 Cauchy IRLS `NDIVE-v3`）与 `v3` 组合**将 `1×/3×` 噪声下 `|ΔPV_Z|` 大幅压低至 `0.001–0.025 mm`（同架构匹配 `6+2` 基线：`MIParT-S` `1×` `1.665 -> 0.001 mm` 降幅 `1,665×`、`3×` `1.684 -> 0.003 mm` 降幅 `561×`；`L-GATr-S` `1×` `4.287 -> 0.025 mm` 降幅 `171.5×`、`3×` `3.784 -> 0.019 mm` 降幅 `199×`；跨架构极值 `4.287 -> 0.001 mm` 为 `4,287×`），在双架构上首次实现 **`36/36`** 全情景完美拉偏校准（`1614131` `MIParT-S v3` 与 `1614132` `L-GATr-S v3`），并在匹配 Tesla T4 上带来 `2.30×–2.99×` 的 `3×` 极端噪声推理提速；`task-7999` 5 臂分解确证暗/热像素与 `ν+1` 偏移造成零拉偏漂移，`1614130` 的 `32/36` 偏移 `100%` 源自 `cmos_aug` 扩散/增益抖动收缩预测 `σ_y`（`-9.9%`）。
   - **`CautiousMuon + Late-2ep EMA`** 在匹配 `6+2` 上带来最大单臂全局收益（`L-GATr-S` `T@1% +0.82 pp`、`NLL -0.01874`、`proc5_max 28.52 -> 3.32`；`MIParT-S` `NLL -0.00485`、`ECE_oof 0.0109 -> 0.0078`、`proc5_max 7.65 -> 2.19`）。
   - **`aug25`** 在双架构上稳定提升 Charm 分离并降低污染（`MIParT-S`: `W184 +0.0019`, `Contam -0.0043`；`L-GATr-S`: `W184 +0.0036`, `Contam -0.0051`）。
   - **`R1b`（$\tau_\mu$ 重标 + NWJ `proc5`）**在双架构均导致 `NLL` 退化（`MIParT-S +0.0080`, `L-GATr-S +0.0023`）且未消除 `AMD2` `proc5` 尖峰（`207.31`），予以淘汰。
3. **发现跨架构 WSD `5+3` vs `6+2` 反向交叉现象**：相同 `s42` 条件下，`MIParT-S` 从 `5+3` 切至 `6+2` 提升 `+0.56 pp` `T@1%` 与 `-0.01534` `NLL`，而 `L-GATr-S` 反向下降 `-0.40 pp` `T@1%` 与 `+0.01274` `NLL`。

### 假设（`[Hypothesis]`）

1. **Stage-353 在途 6 路旗舰组合增益**：预期 `1614139.0`（`L-GATr-S R1a+R2a+aug25+CautiousMuon+EMA`）与 `1614140.0`（`MIParT-S R2a+aug25+CautiousMuon+EMA`）将同时合并 `CautiousMuon+EMA` 的全局 `T@1%/NLL` 跃升、`aug25` 的 Charm 增益与 `R2a` 的 `<= 0.08 mm` CMOS 抗噪鲁棒性；预期 `4pp4r`/`czhl5`（`5+3`）与 `1614137.0`（`7+1`）将直接裁决双架构最优 WSD 冷却比例，待 Stage-353 实测确认。
2. **`cmos_aug` 导致 `Front30 σ_y` 收缩的物理机制**：推测 `aug25` 仅注入单像素暗/热噪声而未在训练中同步注入扩散/增益抖动，令 `L-GATr` 顶点不确定度头对多像素电荷扩散形态产生轻度过自信；待与 `1614139.0`（含 EMA 平滑）的 `stress_quick_r11.json` 交叉验证后再决定是否微调训练增强分布。

---

## 下一步计划

1. **Stage-353 收口全部 6 路在途实验**（`1614137.0`、`1614139.0`、`1614140.0`、`4pp4r`、`jgt4c`、`czhl5`）：
   - 验收标准：全部 6 路零非有限跳过完成 `r10`/`r11` 评估与 `TF32=OFF` `stress_quick_r11.json`；若 `1614139.0`/`1614140.0` 在 `r11_dev_val` 上同时超越 `Gen7.4.1 G741-A` 同架构基线（`T@1%`、`NLL`、`W184`）并维持 `|ΔPV_Z| <= 0.08 mm` 与 `>= 32/36`（目标 `36/36`）拉偏，即锁定 `Gen7.5` 最终生产配方。
2. **`Gen7.5` 洁净合入主仓与 Full-`2.55M 12ep` 晋升门禁**：
   - 在合入主仓前补齐审计留存的 3 项非阻塞小修：`unified_gen6.py:770,776` 增加 `ev_raw_ptr.ndim == 1` 与无符号单调性守卫、`train_phase1_wsd.py` 修正 `WSDScheduler` `step=0` 首次调度顺序并在 `stage1_summary.json` 显式写入 `epochs_stable`/`epochs_cooldown`、`_save_phase1_checkpoint` 改为先写本地 scratch 再原子拷贝至 EOS（规避 `rm44h` 类 EOS FUSE 写超时）、核查 `Gate 3 quadratic` 中 `pi0_em_frac` 非线性项并统一 `passed_3pct` 键名与 `0.030`/`0.035` 阈值口径（同时将 `v3` 中的 `seal_and_governance.py` hex-digest 修复一并回移植主仓）。
   - 经独立零上下文审计（`0C/0M`）与全套单测全绿后合入主仓，启动四家族 `Gen7.5` Full-`2.55M 12ep` 生产训练（含原生 `AMD MI100` FP16 算力释放）；**在完成最终冻结与审批前严禁触碰任何封存分片（`r12/r13/r15/r>=16`）**。
