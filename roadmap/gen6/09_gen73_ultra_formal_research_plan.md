# Pinpoint `Gen7.3-Ultra` 正式研究与投产执行计划（Formal Research & Production Execution Plan）

- **文档定位**：Pinpoint-Gen6/Gen7 总体路线图 **Deliverable 09（现行正式投产基线与下一代研究纲领）**，正式承接并升级 [05_controlled_experimental_roadmap.md](./05_controlled_experimental_roadmap.md) 的受控实验与治理宪章，将已完成合入主仓库并全项击败历史基线的 **`Gen7.3-Ultra`** 确立为正式大规模投产主线。
- **代码基线与审计凭证（`[Fact]`）**：
  - 仓库主分支 `HEAD = 30a1d49`（`feat(gen6): land Gen7.3-Ultra architecture, 40-107x compiler stack, and 15/15 r11_dev_val breakthrough`，累计 31 个经独立逐行审计的文件，`+11,999 / -996` 行）；
  - 独立零上下文 `gemini-4-neon-xhigh` Line-1-to-EOF 终审：**Group A PASS**（`0` critical、`7` non-blocking minor，Board `#936`）+ **R2 修复复审 PASS**（`0` critical、`1` non-blocking minor，Board `#942`，全部闭环 `#934` 发现的 `C1/C2/C3/M2`）；
  - 双环境自动化单测全绿：**`95/95 PASS`**（`LCG_108_cuda` PyTorch `2.7.1` + Triton `3.3.1`）与 **`42/42 PASS`**（`LCG_106_cuda` PyTorch `2.3.1`）；**`14/14`** 历史 Gen6 YAML 配置 `config_sha256()` 比特一致零漂移；
  - 实时 Gate-0 签字凭证：`/eos/home-x/xcheng/FASER/Pinpoint/results/gen6/pre_train_audit_signoff.json` 已签署 `git_sha = 30a1d49...`，覆盖全部 **`26/26`** 核心源码文件（`GEN6_CORE_AUDIT_FILES`，含 `silicon_gen7.py`、`calorimeter_gen7.py`、`gen7_fusion.py`），`gate0_open_blockers = 0`，`G1–G7` 全项 `PASS`。
- **关联文档**：
  - 架构总索引：[README.md](./README.md)
  - 现状与瓶颈审计：[01_current_architecture_and_bottleneck_audit.md](./01_current_architecture_and_bottleneck_audit.md)
  - 受控实验路线图与治理宪章：[05_controlled_experimental_roadmap.md](./05_controlled_experimental_roadmap.md)
  - 工程实施规范与 `G1–G7` 审计规程：[07_implementation_ready_technical_design.md](./07_implementation_ready_technical_design.md)
  - 全像素分辨率专题研究：[08_full_pixel_resolution_study.md](./08_full_pixel_resolution_study.md)
  - Stage 346 Phase-2 v3 晋级报告：[2026-12-06_stage346_wave4_d2_m3_evaluation_verdict.md](../../workbook/2026-12-06_stage346_wave4_d2_m3_evaluation_verdict.md)
  - Stage 347 `16x8` 混杂审计报告：[2026-12-07_stage347_pilot_p0a_m3_evaluation_and_confounder_audit.md](../../workbook/2026-12-07_stage347_pilot_p0a_m3_evaluation_and_confounder_audit.md)
- **基线日期、合规与认识论契约**：2026-12-10；全程严格遵守 `Gen6SealAuditGuard`，对封存集 `r12`（`Gen6-Holdout-Int`）、`r13`（`Gen6-Reserve-Holdout`）、`r15`（永久退役）及 `r >= 16`（`Cal-A` / `Cut-B` / `Confirm` / `sealed_truth_meta/`）保持 **0 次访问**（`seal_violations = 0`）。本文严格区分 **`[Fact]`**（全部核验自实测 EOS JSON、`Pinpoint_G4` 源码与主仓库 `HEAD=30a1d49`）与 **`[Hypothesis]`**（Wave 1 预期收益、墙钟估算与 `Gen7.4` 架构设计）；一切尚未运行的投产任务与指标明确标注为 **`未测量`**。

---

## 1. 架构与速度范式切换（Gen6 Legacy $\to$ `Gen7.3-Ultra`）

### 1.1 范式跃迁总览（`[Fact]`）

`Gen7.3-Ultra` 在保留 `Engine 0` 原生 `20.8000 × 22.8000 μm` 全像素物理保真度与全 15 层硅/54 站量能器/分层 96 槽磁谱仪观测路径的基础上，以 **双路径紧凑活性硅前端（`split_path_g7`）+ 稀疏 2D 闪烁条去饱和量能器（`sparse_2d_bar_desat_g7`）+ 阵面核门控锚点路由（`cal_lead8_g15_pk2_siR10_ge2`）+ 32 粒子槽融合（`static_mipart_32` / `flash_lgatr_32`）+ 15 子模块全编译 BF16 栈**，彻底打破 Gen6 Legacy（`pilot_p0b` / `p0_clean_b16x8`）长达 `37–78 h` 的训练瓶颈：

- **双旗舰异构架构实测规格（`[Fact]`）**：
  - **`Gen7.3 MIParT`**（[gen7_small_g7f.yaml](./configs/gen7_small_g7f.yaml)，`config_sha256 = b56ba1d2...`）：`10,147,407` 参数，`4.7365 GFLOPs/evt`（推理 `@ B=256`），推理峰值显存 `1,154.5–1,180.2 MB`（`1.13–1.15 GiB`），训练峰值显存 `8,223.6–9,441.0 MB`（`8.03–9.22 GiB`，`B=128x1`）。
  - **`Gen7.3 Flash-L-GATr`**（[gen7_small_g7f_lgatr.yaml](./configs/gen7_small_g7f_lgatr.yaml)，`config_sha256 = da69a270...`）：`9,522,435` 参数，`4.6958 GFLOPs/evt`（推理 `@ B=256`），推理峰值显存 `1,171.7 MB`（`1.14 GiB`），训练峰值显存 `4,993.2–6,571.6 MB`（`4.88–6.42 GiB`，`B=64x2` on `2g.24gb`）。
- **仅用 30% 数据从头训练即全项击穿历史基线（`[Fact]`）**：上述 3 个 `Gen7.3-Ultra` 验证跑次（`s42`、`s43`、`lgatr_s42`）均**零预训练从头训练**，仅使用开放训练集 `Gen6-Train` 的 30.0%（`r00:r01:r02`，`765,000 / 2,548,118` 事例，`5+3` WSD 8 epochs），在完全未见的 `r11_dev_val`（`N = 252,667`）上**全部 3 个独立跑次逐一在 15/15 核心物理与顶点指标上全面击败所有历史基线**（含 `Gen7.2b`、`pilot_p0b`、`p0_clean_b16x8` 与经 Phase-0C 预训练的 `pilot_a_ft`），同时全部通过 `9/9` PV Pulls、将 `SV Pull p68 Z` 由 `1.40–1.53` 闭合至 **`0.973–0.984`**，并经用户批准的 4-体制温度标定实现 **`OOF_ECE = 0.0101–0.0127`**。
- **尚未释放的 `3.33×` 数据红利（`[Fact]`）**：开放训练集全部 10 个无损 `R3` `mmap_dir` 分片 `cache/r00..r09`（`2,548,118` 事例，`53.59 GB`，较 `r00:r01:r02` 多 **`3.331×`**）以及 `cache/r14`（`252,000` 纯无标签 `Pure-SSL` 事例，`3.26 GB`，`truth_columns_count = 0`）、`r10`（`253,000`，`5.32 GB`）、`r11`（`252,667`，`5.31 GB`）均已就绪于 EOS；HTCondor H100 NVL 节点 `/pool` 具备 **`5.9 TB`** 可用本地 NVMe（实测 `15.34 GB` `r00:r01:r02` 仅 `118 s` 完成本地拉取，速率 `108–165 MB/s`）。

### 1.2 未见 `r11_dev_val`（`N = 252,667`）实测 15/15 全胜对比表（`[Fact]`）

> 数据来源：全部直接交叉核验自 EOS `eval_profile.json`（路径前缀 `/eos/home-x/xcheng/FASER/Pinpoint/results/gen6/`：`bench_gen7_isolated/runs/{gen73_ultra_g7f_s42,gen73_ultra_g7f_s43,gen73_ultra_lgatr_s42,gen72b_ultra_g7f_s43}/evals/r11_dev_val/` 与 `evals/{pilot_p0b_floorless_kink_s43,s44,p0_clean_8m_b16x8_s42..44,pilot_a_superjepa_ft_amd_fp16_s42}/r11_dev_val/`）。

| 编号与评估指标（`r11_dev_val`, `N=252,667`） | `Gen7.3 MIParT s42` (`A100, 128x1`) | `Gen7.3 MIParT s43` (`H100 NVL, 128x1`) | `Gen7.3 L-GATr s42` (`2g.24gb, 64x2`) | `Gen7.2b s43` (`A100, 128x1`) | `pilot_p0b` (`s43 / s44`, Mean) | `p0_clean_b16x8` (`s42/43/44` Mean) | `pilot_a_ft s42` (`MI100 fp16`) | `Gen7.3` 最优 vs 历史最优增量 |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **1. `Global T@1% FPR`** ($\uparrow$) | `20.52%` | `20.65%` | **`20.68%`** | `16.84%` | `16.46% / 15.65%` (`16.06%`) | `15.11%` | `16.62%` | **`+3.84 pp`** (vs `Gen7.2b`) / **`+4.06 pp`** (vs Legacy) |
| **2. `Global T@0.1% FPR`** ($\uparrow$) | `7.95%` | `7.78%` | **`8.07%`** | `5.92%` | `5.82% / 5.37%` (`5.59%`) | `5.11%` | `5.76%` | **`+2.15 pp`** (vs `Gen7.2b`) / **`+2.25 pp`** (vs Legacy) |
| **3. `Front30 T@1% FPR`** ($\uparrow$) | **`26.50%`** | `25.56%` | `25.04%` | `18.71%` | `16.74% / 14.24%` (`15.49%`) | `16.43%` | `18.31%` | **`+7.79 pp`** (vs `Gen7.2b`) / **`+8.19 pp`** (vs Legacy) |
| **4. `Front30 T@0.1% FPR`** ($\uparrow$) | `11.50%` | **`14.06%`** | `10.45%` | `6.06%` | `5.79% / 4.85%` (`5.32%`) | `5.48%` | `5.01%` | **`+8.00 pp`** (vs `Gen7.2b`) / **`+8.27 pp`** (vs `p0b`) |
| **5. `Global BA4`** ($\uparrow$) | `60.68%` | **`60.76%`** | `59.83%` | `57.60%` | `55.76% / 55.10%` (`55.43%`) | `54.66%` | `56.56%` | **`+3.16 pp`** (vs `Gen7.2b`) / **`+4.20 pp`** (vs Legacy) |
| **6. `cond_BA3 (e/μ/NC)`** ($\uparrow$) | `73.66%` | **`73.71%`** | `72.64%` | `71.09%` | `69.12% / 68.66%` (`68.89%`) | `68.37%` | `69.76%` | **`+2.62 pp`** (vs `Gen7.2b`) / **`+3.95 pp`** (vs Legacy) |
| **7. `Front30 BA4`** ($\uparrow$) | **`69.45%`** | `68.84%` | `68.06%` | `64.67%` | `63.40% / 62.69%` (`63.05%`) | `63.18%` | `64.19%` | **`+4.78 pp`** (vs `Gen7.2b`) / **`+5.26 pp`** (vs Legacy) |
| **8. `NLL (4-class)`** ($\downarrow$) | `0.6788` | **`0.6754`** | `0.6923` | `0.7024` | `0.7177 / 0.7159` (`0.7168`) | `0.7189` | `0.7247` | **`-0.0270`** (vs `Gen7.2b`) / **`-0.0405`** (vs Legacy) |
| **9. `Brier Score`** ($\downarrow$) | `0.3577` | **`0.3569`** | `0.3665` | `0.3772` | `0.3894 / 0.3882` (`0.3888`) | `0.3909` | `0.3886` | **`-0.0203`** (vs `Gen7.2b`) / **`-0.0313`** (vs Legacy) |
| **10. `Tau vs W184 Charm AUROC`** ($\uparrow$) | **`0.7564`** | `0.7558` | `0.7489` | `0.7381` | `0.7330 / 0.7309` (`0.7319`) | `0.7290` | `0.7367` | **`+0.0183`** (vs `Gen7.2b`) / **`+0.0197`** (vs Legacy) |
| **11. `Charm Head AUROC`** ($\uparrow$) | **`0.7451`** | `0.7418` | `0.7387` | `0.7153` | `0.7037 / 0.7040` (`0.7038`) | `0.6960` | `0.7158` | **`+0.0298`** (vs `Gen7.2b`) / **`+0.0293`** (vs Legacy) |
| **12. `PV MAE X` [mm]** ($\downarrow$) | **`1.4887`** | `1.4979` | `1.6924` | `2.0987` | `1.8466 / 1.8764` (`1.8615`) | `1.9247` | `1.9514` | **`-0.3579 mm`** (`-19.4%` vs `p0b s43`) |
| **13. `PV MAE Y` [mm]** ($\downarrow$) | `1.5052` | **`1.4640`** | `1.6071` | `2.2023` | `1.9360 / 1.8463` (`1.8911`) | `2.1156` | `1.9039` | **`-0.3823 mm`** (`-20.7%` vs `p0b s44`) |
| **14. `PV MAE Z` [mm]** ($\downarrow$) | `5.4797` | `5.7471` | **`5.4027`** | `6.2045` | `7.6658 / 7.8764` (`7.7711`) | `7.9789` | `8.6985` | **`-0.8018 mm`** (vs `Gen7.2b`) / **`-2.2631 mm`** (vs `p0b`) |
| **15. `SV MAE 3D` [mm]** ($\downarrow$) | **`18.0627`** | `18.2865` | `18.1623` | `19.6191` | `19.2022 / 19.2756` (`19.2389`) | `19.6046` | `19.6081` | **`-1.1395 mm`** (vs `p0b s43`) |
| *附加健康：* `SV Pull p68 Z` (目标 `1.00`) | **`0.9837`** | `0.9832` | `0.9728` | `0.9189` | `1.4340 / 1.4423` (`1.4381`) | `1.4692` | `1.4598` | 彻底闭合 `1.44 -> 0.98` |
| *附加健康：* `PV Pulls ∈ [0.85, 1.15]` | **`9/9`** | **`9/9`** | **`9/9`** | `9/9` | `9/9` / `8/9` | `7/9` / `6/9` / `8/9` | `7/9` | `3/3` 全满 `9/9` |
| *附加标定：* `OOF-Calibrated ECE` (`15-bin`) | `0.0127` | `0.0108` | **`0.0101`** | `0.0103` | `未测量` | `未测量` | `未测量` | 用户批准标定口径达标 |
| *诊断参考：* `Raw ECE` (`T=1.0`, 无标定) | `0.0492` | `0.0470` | `0.0496` | `0.0341` | `0.0226 / 0.0236` (`0.0231`) | `0.0144` | `0.0396` | 由 `--regime-oversample` 过曝光驱动（见 §3.4） |

#### `MIParT` vs `Flash-L-GATr` 跨观测体制互补性实证（`[Fact]`，`eval_extended_scorecard.json` on `r11_dev_val`）

| 观测体制（`r11_dev_val` 事例数 $N$） | 核心互补指标 | `Gen7.3 MIParT s42` | `Gen7.3 MIParT s43` | `Gen7.3 Flash-L-GATr s42` | `Gen7.2b s43` | 结构互补归因（`[Fact]`） |
| :--- | :--- | :---: | :---: | :---: | :---: | :--- |
| **`Front30_obs`** (`N=21,983`) | `T@1% / T@0.1%` | **`26.50%`** / `11.50%` | `25.56%` / **`14.06%`** | `25.04%` / `10.45%` | `18.71%` / `6.06%` | `MIParT` 主导 `Front30` 总体与 Charm 判别 |
| **`Front30_obs`** (`N=21,983`) | `PV X / Y / Z` [mm] | `1.093 / 2.060 / 6.405` | **`1.052`** / `2.062 / 6.446` | `1.140` / **`2.020`** / **`6.347`** | `3.248 / 4.249 / 7.832` | `Gen7.3` 锚点将 `PV X/Y` 压降 `2.1–3.1×`；遗留 `1.95×` X/Y 不对称（见 §3.1） |
| **`Front30_obs`** (`N=21,983`) | `tau_mu@0.1%` / `trk_ge2` / `has_2pl` | `1.68%` / `6.85%` / `8.26%` | `2.23%` / `22.07%` / `24.38%` | **`3.35%`** / **`62.30%`** / **`77.54%`** | `0.00%` / `20.24%` / `20.51%` | `L-GATr` 主导 $\tau \to \mu$ 极尾部与多径迹激活（含 `64x2` 混杂，见 §3.2） |
| **`Interm150_obs`** (`N=10,893`) | `T@1% / T@0.1%` / `PV X/Y` [mm] | `20.86% / 8.12%` / `1.213/1.230` | `21.30%` / **`11.64%`** / `1.216/1.224` | **`22.17%`** / `11.09%` / `1.307/1.338` | `15.70% / 6.37%` / `2.937/2.889` | `L-GATr` 领先 `Interm150 T@1%`；`PV X/Y` 完全对称（`1.00×`） |
| **`ScintOnly_obs`** (`N=167,030`) | `T@1% / T@0.1%` / `PV X/Y` [mm] | `19.97% / 7.62%` / `1.676/1.651` | `20.10% / 7.50%` / `1.686/1.601` | **`20.17%` / `8.20%`** / `1.846/1.740` | `16.72% / 6.06%` / `2.115/2.179` | `L-GATr` 主导占比 `66.1%` 的 `ScintOnly` 极低假正率尾部（`+0.6–0.7 pp`） |
| **`InBore_obs`** (`N=52,761`) | `T@1%` / `tau_mu@1%` / `eCC E_hat/E_vis` | `19.52%` / `10.05%` / `1.0730` | **`20.35%` / `11.68%`** / `1.0784` | `19.55%` / `9.24%` / `1.0721` | `16.73%` / `8.70%` / `1.0777` | 全模型在 `InBore` 出现 `+7.2%–7.8%` `eCC` 能量过估（`E_cal/E_vis=0.832–0.839`，见 §3.3） |

### 1.3 H100 NVL 10-Spec 吞吐 / MFU 与端到端 8-Epoch 墙钟加速（`[Fact]`）

#### 表 1.2：同卡 `NVIDIA H100 NVL`（`b9pgpun003.cern.ch`, `95.3 GiB`, `132 SMs`, `835.5 TFLOPS BF16`, PyTorch `2.7.1` + Triton `3.3.1`, Cluster `1591184.0`）10-Spec 实测基准

> 数据来源：`h100_g72c_ultra_results.json`（全部 `10/10` 规格完成、`15/15` 子模块编译、`6/6` 训练/Phase-0C 规格 **`0` NaN 梯度**）对比同卡 Legacy 基准 `h100_g71_ultra_results.json`（`base_pilot_p0b_B16`: Train `24.66 ev/s` / Eval `84.12 ev/s`；`base_pilot_p0c_B16`: `10.80 ev/s`；`base_pilot_d2_p0a_B64`: `21.35 ev/s`；`base_p0_clean_B128`: Train `207.83 ev/s` / Eval `583.75 ev/s`）。

| 基准规格 ID（`h100_g72c_ultra_results.json`） | 任务阶段 | Batch | 吞吐 `[ev/s]` | 中位步时 `[ms]` | 峰值 VRAM `[MiB]` | `GFLOPs/ev` | 实测 `TFLOPS` | `MFU` | 梯度 NaN | 相对 Legacy 加速倍数 |
| :--- | :---: | :---: | ---: | ---: | ---: | ---: | ---: | ---: | :---: | :--- |
| `g72_mipart64_train_B128_compile` | Phase-1 Train | `128` | `985.63` | `129.87` | `7,390.9` | `16.036` | `15.81` | `1.89%` | `0 / 694` | `40.0×` vs `p0b B16` (`4.7×` vs `p0_clean`) |
| **`g72_mipart64_train_B256_compile`** | **Phase-1 Train** | **`256`** | **`1,658.91`** | **`154.32`** | **`12,911.3`** | **`15.116`** | **`25.08`** | **`3.00%`** | **`0 / 694`** | **`67.3×`**（`67.27×` vs `p0b B16`；`8.0×` vs `p0_clean`） |
| **`g72_mipart64_eval_B256_compile`** | **Eval Forward** | **`256`** | **`8,983.57`** | **`28.50`** | **`772.6`** | **`4.952`** | **`44.49`** | **`5.32%`** | — | **`106.8×`**（`106.79×` vs `p0b B16`；`15.4×` vs `p0_clean`） |
| **`g72_mipart64_p0c_B128_compile`** | **Phase-0C JEPA** | **`128`** | **`694.23`** | **`184.38`** | **`7,288.0`** | **`20.602`** | **`14.30`** | **`1.71%`** | **`0 / 711`** | **`64.3×`**（`64.28×` vs `p0c B16`） |
| **`g72_mipart64_p2_7pass_B128_compile`** | **Phase-2 7-Pass** | **`128`** | **`567.73`** | **`225.46`** | **`660.0`** | **`36.228`** | **`20.57`** | **`2.46%`** | — | **`26.6×`**（`26.59×` vs `d2_p0a B64`） |
| `g72_lgatr64_train_B128_compile` | Phase-1 Train | `128` | `1,032.90` | `123.92` | `7,403.7` | `15.848` | `16.37` | `1.96%` | `0 / 702` | `41.9×` vs `p0b B16` |
| `g72_lgatr64_train_B256_compile` | Phase-1 Train | `256` | `1,604.80` | `159.52` | `12,924.0` | `14.961` | `24.01` | `2.87%` | `0 / 702` | `65.1×` vs `p0b B16` |
| `g72_lgatr64_eval_B256_compile` | Eval Forward | `256` | `8,944.22` | `28.62` | `771.1` | `4.911` | `43.93` | `5.26%` | — | `106.3×` vs `p0b B16` |
| `g72_lgatr64_p0c_B128_compile` | Phase-0C JEPA | `128` | `640.63` | `199.81` | `7,283.2` | `20.439` | `13.09` | `1.57%` | `0 / 719` | `59.3×` vs `p0c B16` |
| `g72_lgatr64_p2_7pass_B128_compile` | Phase-2 7-Pass | `128` | `562.16` | `227.69` | `665.3` | `35.943` | `20.21` | `2.42%` | — | `26.3×` vs `d2_p0a B64` |

#### 表 1.3：端到端 8-Epoch（`r00:r01:r02` `765k`, `5+3` WSD）真实作业墙钟对照（`[Fact]`）

| 作业 / 运行 ID | 硬件平台与 Batch | 8-Epoch 纯训练墙钟 | 端到端总墙钟（含 `r10+r11` 评估） | 峰值训练 VRAM | 相对 `pilot_p0b` 端到端加速 |
| :--- | :--- | :---: | :---: | :---: | :---: |
| `pilot_p0b` (`1588091.4/.5`, `s43/s44`) | HTCondor GPU, `B=16x8` | — | **`77.80 h / 78.11 h`**（均值 **`77.96 h ≈ 78.0 h`**） | `~9.5 GiB` | `1.0×`（Legacy 基准） |
| `p0_clean_b16x8` (`1590732.0`, `s42`) | HTCondor GPU, `B=16x8` | — | **`37.36 h`** | `~3.8 GiB` | `2.1×` |
| `gen73_ultra_g7f_s42` (`kf_nv_a100`) | Kubeflow `A100-PCIE-40GB`, `B=128x1` | `6h19m` (`6.32 h`) | **`7h07m` (`7.11 h`)**（含启动 `7h10m`） | `9.22 GiB` | `11.0×` |
| `gen73_ultra_lgatr_s42` (`1591193.0`) | Condor `H100L MIG 2g.24gb`, `B=64x2` | `5h52m` (`5.87 h`) | **`6h26m` (`6.43 h`)**（含拉取 `6h28m`） | `6.42 GiB` | `12.1×` |
| **`gen73_ultra_g7f_s43` (`1591192.0`)** | **Condor `NVIDIA H100 NVL`, `B=128x1`** | **`2h22m` (`2.37 h`)** | **`2h31m` (`2.52 h`)**（含 `118 s` 拉取 `2h33m`） | **`9.13 GiB`** | **`31.0×`**（`77.96 / 2.519 = 30.95×`） |

---

## 2. 正式投产 Wave 1 执行方案（Exact Run Matrix & Compute Allocation）

### 2.1 执行前提与四波并行编排图

Wave 1 全部任务锁定于冻结主仓库代码基线 **`HEAD = 30a1d49`**（待 Stage 348 文档提交后重签 `pre_train_audit_signoff.json` 并打包干净源码包 `/eos/home-x/xcheng/FASER/Pinpoint/results/gen6/gen73_prod/gen73_prod_src.tar.gz`）；**任何 Wave 1 脚本、HTCondor `.sub` 与 Kubeflow YAML 在提交前均须先通过独立零上下文 `gemini-4-neon-xhigh` Line-1-to-EOF 审计（Hard Gate `G6-Audit`）**。当前全部 Wave 1 产物状态为 **`未测量`**。

```mermaid
flowchart LR
    AUD["Hard Gate G6-Audit\n26/26 Core SHA-256 + Runner/YAML Audit\nHEAD=30a1d49 + Signoff JSON"]

    subgraph W1A["Wave 1A: 765k M=3 De-Confounded\n4x Condor H100 NVL/H200 | workday | B=128x1 | ~2.5h"]
        A1["MIParT s44 (completes M=3)"]
        A2["Flash-L-GATr s42/s43/s44_b128\n(eliminates 2g.24gb B=64x2 confounder)"]
    end

    subgraph W1B["Wave 1B: Full 2.55M (r00..r09) Flagship\n4x immediate -> 8x M=4 | tomorrow | B=128x1 | ~9.5h"]
        B1["Immediate 4x: MIParT s101-102 + L-GATr s101-102 (12-ep WSD)"]
        B2["Full M=4 (+4x): MIParT s103-104 + L-GATr s103-104 (Gate 4 CV)"]
        B3["Extensions: 16-ep Scratch Control (6x) + Gen7.3-Medium ~21M (3x)"]
    end

    subgraph W1C["Wave 1C: Phase-0C SuperJEPA + Robustness\nCondor H100/A100 (bf16) + 2x Kubeflow AMD MI100 (fp16 isolated)"]
        C1["Native Gen7.3 bf16 P0C (r00:02+r14) -> 8-ep P1 FT\nMIParT s101 + L-GATr s101 (expand to s102-103)"]
        C2["Gen7.2b latest.pt Warm-Start Probe (s42)\n(C1 filter check; EXCLUDED from bf16 Gate 4)"]
        C3["MI100 #1: Full 2.80M P0C RankMe/erank\nMI100 #2: StressGen6-Realistic + Dual Gate-A"]
    end

    subgraph W1D["Wave 1D: Phase-2 v3 + r10 Cal + Ensemble\n1x Kubeflow NV + Condor A100 | ~2.2h/seed"]
        D1["Phase-2 v3 Zero-Drift Tail\nSpectralTailHydraLoRA + SOPA-S + INFERNO-v2"]
        D2["Frozen r10 Temp T*_r10 + MIParT+L-GATr alpha*_r10\nZero-Fit r11 McNemar / DeLong / 2k Boot / 8-Nuisance PLR"]
    end

    GATE["r11_dev_val Promotion Gate\n9/9 Pulls | M=4 CV < 4.5% | Raw Gate 1/2 | Stress PASS"]

    AUD --> W1A
    AUD --> W1B
    AUD --> W1C
    AUD --> D1
    W1A --> D1
    W1B --> D1
    W1C --> GATE
    D1 --> D2
    D2 --> GATE
```

### 2.2 精确投产运行矩阵（Exact Run Matrix）

> **存储与提交目录规范**：HTCondor 提交文件与 Kubeflow YAML 统一置于 `/afs/cern.ch/user/x/xcheng/condor/Pinpoint/gen73_prod_wave1/`（`< 5 MB`）；全部日志、模型检查点与评估 JSON 写入 `/eos/home-x/xcheng/FASER/Pinpoint/results/gen6/gen73_prod/{runs,logs}/`。表中墙钟与 GPU-h 估算基于表 1.3 `H100 NVL` 实测吞吐线性外推，标注为 **`[Hypothesis]`**；全部待跑实验物理指标均为 **`未测量`**。

| 波次 | 运行 ID / 作业族 | 配置文件与架构 | 训练数据分片与规模 | 周期与批配置 | 硬件资源与提交文件 | 预计单作业墙钟 / 总算力 (`[Hypothesis]`) | 核心科学目的与验收标准 |
| :---: | :--- | :--- | :--- | :--- | :--- | :---: | :--- |
| **1A** | `gen73_prod_mipart_765k_s44` | `gen7_small_g7f.yaml` (`MIParT`, `10.15M`) | `r00:r01:r02` (`765k`) | `8 ep (5+3 WSD)`, **`B=128x1`**, `s44` | `1× Condor H100 NVL/H200` (`workday`, `VRAM>=38GB`, `submit_wave1a_765k_m3.sub`) | `~2.5 h` / `~2.5 GPU-h` | 与既有 `s42/s43` 组成无混杂 `B=128x1` `M=3` `MIParT` 基准 |
| **1A** | `gen73_prod_lgatr_765k_s42_b128`, `s43_b128`, `s44_b128` | `gen7_small_g7f_lgatr.yaml` (`Flash-L-GATr`, `9.52M`) | `r00:r01:r02` (`765k`) | `8 ep (5+3 WSD)`, **`B=128x1`**, `s42..44` | `3× Condor H100 NVL/H200` (`workday`, `VRAM>=38GB`, `submit_wave1a_765k_m3.sub`) | `~2.5 h` / `~7.5 GPU-h` | 消除 `2g.24gb` `B=64x2` `cap=2048` 微批混杂；建立 `M=3` `Flash-L-GATr` 公平头对头基准 |
| **1B** *(立即 `4×`)* | `gen73_prod_mipart_full2p55m_s101..s102`, `gen73_prod_lgatr_full2p55m_s101..s102` | `gen7_small_g7f.yaml` (`2×`) + `gen7_small_g7f_lgatr.yaml` (`2×`) | **`r00..r09`** (`2,548,118` raw, **`3.33×`** 数据) | **`12 ep (8+4 WSD)`**, **`B=128x1`**, `s101..102` | `4× Condor H100 NVL/H200` (`tomorrow`, `VRAM>=75GB`, `12 CPU`, `48GB RAM`, `submit_wave1b_full2p55m.sub`) | `~9.5 h` / `~38 GPU-h` | 验证全量 `2.55M` + `12-ep` WSD 数据缩放斜率；验证 `/pool` 本地 NVMe 全量 `~64 GB` 拉取效率 |
| **1B** *(补全 `M=4`)* | `gen73_prod_mipart_full2p55m_s103..s104`, `gen73_prod_lgatr_full2p55m_s103..s104` | 同上 (`2× MIParT` + `2× L-GATr`) | **`r00..r09`** (`2.55M`) | **`12 ep (8+4 WSD)`**, **`B=128x1`**, `s103..104` | `+4× Condor H100 NVL/H200` (`tomorrow`, `VRAM>=75GB`) | `~9.5 h` / `~38 GPU-h` | 凑齐双方独立 $M=4$ 种子 (`{101..104}`)，闭环 ATLAS `Gate 4` (`CV < 4.5%`) |
| **1B-Ext** *(后续对照)* | `gen73_prod_{mipart,lgatr}_765k_16ep_s42..s44` (`6×`) + `gen73_med_mipart_full2p55m_s101..s103` (`3×`) | `Gen7.3-Small` (`16-ep` 对照) + **`Gen7.3-Medium`** (`d_si=192, d_cal=192, d_fuse=384, ~21M`) | `r00:r01:r02` (`16-ep`) / `r00..r09` (`Medium`) | `16 ep (10+6 WSD)` / `12 ep (8+4 WSD)`, `B=128x1` | `9× Condor H100 NVL/H200`（分批排队） | `~4.8 h` (`16-ep`) / `~11 h` (`Medium`)；合计 `~62 GPU-h` | ① 为 Wave 1C `8+8` Phase-0C 提供强制等曝光从头对照（`05` §2 Rule 1）；② 锁定 `(N, D)` IsoFLOP 缩放渐近线 |
| **1C** *(原生 `bf16`)* | `gen73_prod_p0c_ft_mipart_s101`, `gen73_prod_p0c_ft_lgatr_s101`（首期 `2×`，后续扩展 `s102..s103` 至 `6×`） | 原生 `Gen7.3` Phase-0C SuperJEPA $\to$ Phase-1 FT (`LLRD=0.85` + DINOv3 Gram) | P0C: `r00:r01:r02+r14` (`1.017M`); P1: `r00:r01:r02` | `8 ep P0C + 8 ep P1`, **`B=128x1`**, `bf16` | `2× -> 6× Condor H100 NVL` (`tomorrow`, `VRAM>=38GB`, `submit_wave1c_p0c_ft.sub`) | `~8.0 h` (`5.5h P0C + 2.5h P1`) / `~16 -> 48 GPU-h` | 验证 `Gen7.3` 原生自监督 + `r14 Pure-SSL` 相对等算力 `16-ep` 从头对照的净物理增益（须每种子独立预训练 SHA-256） |
| **1C** *(迁移探针)* | `gen73_prod_p0c_g72b_warmft_s42` | `Gen7.3 MIParT` 热启动自 `gen72b_ultra_p0c_g7f_amd_s42/latest.pt` | `r00:r01:r02` (`765k`) | `8 ep (5+3 WSD)`, `B=128x1`, `s42` | `1× Condor A100/H100` (`submit_wave1c_p0c_ft.sub`) | `~2.5–6.5 h` | 实测已审计 C1 形状过滤迁移（`693 matched / 4 shape_skipped`，`erank=152.26, dead_dims=0`）；**严禁计入 `bf16 Gate 4` 方差** |
| **1C** *(AMD 隔离)* | `kf_wave1c_amd1_p0c_full2p8m` + `kf_wave1c_amd2_stress_gen73` | `ROCm fp16` Eager (`Gen7.3` P0C 扫描 + `StressGen6-Realistic` / `Dual Gate-A`) | `#1`: `r00..r09+r14` (`2.80M`); `#2`: `r11_dev_val` (`252.7k`) | `#1`: 全量 `RankMe/erank` 扫描; `#2`: `s42/s43/lgatr_s42` 压测 | `2× Kubeflow AMD MI100` (`fp16` 精度严格隔离) | 免费并行算力（`~24–36 h` / `~4 h`） | `#1` 测量 `2.80M` 无监督有效秩与掩码率；`#2` 完成 `Pinpoint_G4@48a9e3d` 暗噪/扩散/系统误差 + `Dual Gate-A == 0.0` 全检 |
| **1D** *(尾部与集成)* | `kf_wave1d_nv_p2_ensemble` + Condor `A100` 批量 Phase-2 v3 | 冻结 Stage-1 + `SpectralTailHydraLoRA + Bounded SOPA-S + Profile-INFERNO-v2` + `r10` 标定/集成 | Phase-2: 同 Stage-1 训练分片；标定与集成权仅拟合于 `r10` (`253k`) | `4 ep`, `eval_every_steps=100`, `quad_add` PLR, `dT1% >= -0.0030` | `1× Kubeflow NV (H100/Blackwell-cu128/A100)` + Condor `A100` | `~2.2 h/seed`（Kubeflow 首期 3 模 `~6.5 h`） | ① 零漂移 (`0.0000`) 闭环 `det/stat > 93%` 系统误差保留与 raw `Gate 1/2`；② 零泄漏冻结 `r10` 温度 $\mathbf{T}^*_{\text{r10}}$ 与 `MIParT + L-GATr` 异构集成在 `r11` 上输出配对检验与 8-nuisance E2E PLR |

### 2.3 Wave 1 关键工程与评估交付细节

1. **Wave 1A 微批去混杂的决定性意义（`[Fact]`）**：在已完成的验证跑次中，`gen73_ultra_lgatr_s42` 运行于 `2g.24gb` 并自动降级为 `B=64x2`（`grad_accum=2`），而 `MIParT s42/s43` 运行于 `B=128x1`。根据 `train_phase1_wsd.py:614` 源码审查，`cl_trk_emb` 损失在每个微批内随机截断 `cap=2048` 个簇，`B=64x2` 令每步监督覆盖量翻倍至 `4,096` 簇。Wave 1A 在 `GPUs_GlobalMemoryMb >= 38000` 上强制 `MIParT` 与 `Flash-L-GATr` 统一执行 **`B=128x1`**，彻底剥离架构真实优势与微批覆盖混杂。
2. **Wave 1C `Gen7.2b` 预训练检查点实情说明（`[Fact]`）**：已完成运行的 `gen72b_ultra_p0c_g7f_amd_s42`（Kubeflow `AMD MI100`, `18h41m`, `63,752` 步）实测表征高度健康：`erank = 152.26`、`participation_ratio = 125.21`、`dead_dims = 0`、`cos_sim = 0.0420`、`moe_max = 0.389`。`#934` 审计发现该目录下 `phase0c_final.pt` 归档损坏，而同目录 **`latest.pt`**（`ep=7, step=63,752`）完整可读且经 `#942` R2 审计在 `cuda:0` 验证通过 C1 形状过滤（`693 matched, 4 shape_skipped [vtx_expert.ffn.{w12,w3}.weight], 0 non-finite`）。因此热启动探针固定加载 `latest.pt` 并严格定性为跨版本/跨精度消融。
3. **Wave 1D `eval_and_profile.py` 冻结 `r10` 校准与预测导出升级（`[Fact]` 现状 + `[Hypothesis]` 目标）**：
   - 当前主仓库 `eval_and_profile.py` 尚未实现 `--export-cal-json` / `--apply-cal-json` 与事件级 `.npz` 预测导出（`[Fact]`，当前仅在单分片内做 5-折 OOF 温度评估）。
   - Wave 1D 须以轻量、独立审计补丁（不修改任何模型前向权重或 `config_sha256`）补齐上述导出/加载接口，在 `r10_dev_screen`（`N=253,000`）上拟合冻结 4-体制温度 $\mathbf{T}^*_{\text{r10}}$ 与凸混合权重 $\alpha^*_{\text{r10}}$，对 `r11_dev_val`（`N=252,667`）执行严格**零拟合样本外（zero-fit out-of-sample）**评估，输出：① 配对精确 McNemar 检验（`1% / 0.1% FPR`）；② 配对 DeLong 检验（`Tau vs W184 Charm AUROC`）；③ `2,000` 次 `chunk_id` 整群块自助法 95% CI；④ 基于零安全 HistFactory `quad_add` 插值的 8-nuisance 真实非线性 E2E Asimov PLR `Z_{0,\text{sys}}^{2\text{t}}`。
4. **Wave 1 物理收益预期（`[Hypothesis]`，全部待实测）**：
   - 基于 Stage 346 实证（`[Fact]`：Phase-2 v3 将 8-nuisance `quad_add` E2E PLR 提升 **`+38.4%`**，`det/stat` 达 **`93.5%`**，`T@0.1%` 中性 `-0.03 pp`）及 `Gen7.3` `765k` 单模型实测（`T@1% = 20.52%–20.68%`、`T@0.1% = 7.78%–8.07%`），预期 **`3.33×` 全量 `2.55M` 数据 + `12–16 ep` WSD（`arXiv:2405.18392`）+ `MIParT + Flash-L-GATr` 异构集成**将把 `r11_dev_val` 推升至 **`Global T@1% >= 23–25%+`**、**`Global T@0.1% >= 9.5–11%+`**，并叠加 Phase-2 v3 闭合 `det/stat > 93%` 系统误差保留与原始 ATLAS `Gate 1 <= 0.05` / `Gate 2 < 1.30`。

---

## 3. 下一代物理前沿（`Gen7.4` Research Frontier — Post-`Gen7.3-Ultra` Freeze）

> **严格冻结纪律**：在 Wave 1A–1D 全部完结并在 `r11_dev_val` 形成完整 `Gen7.3-Ultra` 基线结论之前，**严禁在主线训练分支合入任何 `Gen7.4` 架构变更**。以下 4 项均源于对 `Pinpoint_G4` Geant4 源码、`Gen7.3-Ultra` 真实 `r11_dev_val` 扩展记分卡与 `HEAD=30a1d49` 源码的逐行诊断，严格区分已证实事实 **`[Fact]`** 与下一代假设设计 **`[Hypothesis]`**。

### 3.1 前沿 1：`Pinpoint_G4` `Front30` 纵横非对称与各向异性椭圆硅锚门控

- **物理与源码根因诊断（`[Fact]`）**：
  1. 在 `r11_dev_val` `eval_extended_scorecard.json` 上，`Gen7.3-Ultra` 全部 3 个模型在 `Front30_obs`（`N=21,983`）均呈现显著 `1.84–1.96×` 横向非对称：**`PV_Y = 2.020–2.062 mm` vs `PV_X = 1.052–1.140 mm`**；而同期 `Interm150_obs`（`1.21/1.22 mm`）与 `ScintOnly_obs`（`1.68/1.65 mm`）近乎 `1.00×` 严格对称，`InBore_obs` 更因 `17 μm` vs `580 μm` SCT 弯折面优势呈现反向 **`PV_Y = 0.830–0.870 mm < PV_X = 1.117–1.146 mm`**。
  2. 逐字核验 `Pinpoint_G4/Pinpoint/src/DetectorConstruction.cc:309–323` 与 `Pinpoint_G4/Pinpoint/macros/geom.mac:6–35` 彻底排除了硅像素节距差（`20.8 vs 22.8 μm` 仅差 `2.0 μm`）：**上游 6 个 `PinpointBlock` 模组（`st 0..5`）内仅放置了垂直 X 测量闪烁体条面板（`fScintillatorVertPanelLV`，`10.0 mm` X 节距），完全没有水平 Y 测量条（`fScintillatorHorizPanelLV`）**！水平 Y 闪烁条仅自 `st >= 6`（`FortuneBlock 0`，位于下游 `3–17.1 X_0` 钨板之后，`ConstructScintModuleLV()` `L325–356` 按 `W-V-W-H` 交替排布）才开始出现。
  3. 同时，闪烁体横截面为 `420 × 420 mm`（`42 cm × 42 cm`），而硅传感器横截面为 `266 × 196 mm`（Y 方向仅覆盖 `46.7%`），使 `Front30_obs` 观测集合扩展至 `21,983` 例；而 `src/analysis/flavour/gen6/data_pipeline.py:310–311` 对硅锚点采用了**各向同性圆形门控** `dxy_sq_c = (x_c - cal_x)^2 + (y_c - cal_y)^2 <= 100.0`（即 `10.0 mm` 圆），一旦下游 `st >= 6` 反推的 `cal_y` 偏移超过 `10 mm`，真实硅内主顶点簇即被错误拒斥并回退至粗糙的下游量能器坐标。
- **`Gen7.4` 物理设计（`[Hypothesis]`）**：
  - 针对 `first_real_st <= 5` 的事件，将 `data_pipeline.py:310–311` 的各向同性 `10 mm` 圆替换为与 `Pinpoint_G4` 几何匹配的**各向异性椭圆门控**：
    $$\left(\frac{\Delta x}{10\,\text{mm}}\right)^2 + \left(\frac{\Delta y}{25\,\text{mm}}\right)^2 \le 1$$
    在保持 X 方向 `10 mm` 抗暗噪紧密约束的同时放宽 Y 方向搜索窗，预期在硅有效区内恢复亚 `100 μm` 级 Y 向微顶点锚定、显著收窄 `Front30` `PV_Y` 与 `SV 3D` 误差；须在 `StressGen6-Realistic`（`16,489 / 49,467` 暗像素）下验证该椭圆门控不引入暗噪假锚跳变（`false_si_anchor_rate` 增量 `< 0.5%`）。

### 3.2 前沿 2：批不变每事例 SupCon 与 Gumbel / Straight-Through `trk_mask` 退火

- **物理与源码根因诊断（`[Fact]`）**：
  1. 在 `r11_dev_val` `Front30_obs` 上，`Flash-L-GATr s42`（`B=64x2`）达到 **`trk_ge2 = 62.30%`**（`has_2pl = 77.54%`, `23.16` slots/ev），而 `MIParT`（`B=128x1`）出现 **`3.2×`** 种子间分叉：**`s42 = 6.85%`**（`has_2pl = 8.26%`, `0.80` slots/ev）vs **`s43 = 22.07%`**（`has_2pl = 24.38%`, `2.54` slots/ev），尽管 `MIParT` 仍凭借 `vtx_xattn` 直连 256 亚击中读出（`silicon_gen7.py:2261`）赢得 `Front30 T@1%`。
  2. 源码逐行定位三项叠加机制：① `train_phase1_wsd.py:614` 中 `cl_trk_emb` 余弦对比损失按微批随机截断 `cap = 2048` 簇，使 `B=64x2` 覆盖量翻倍至 `4,096` 簇/步；② `silicon_gen7.py:1926, 2034, 2235` 中 `pl_act = (pw_max > 0.08) & (pw > 0.12)` 与 `trk_primary = has_2pl & (sigmoid(trk_exist_logits) > 0.35)` 在初始化点附近（`sigmoid(-1.2)*0.5 ≈ 0.115`）构成零梯度布尔悬崖，而 `L-GATr` 通过 `gen7_fusion.py:768–780` 将一阶 `Cl(1,3)` `(p4, dr^p)` 几何积梯度直接回传至 `part_phys_head -> h_si` 跃过悬崖；③ `#934` 审计 M1 发现 `gen7_fusion.py:267, 504–507` 中 `part_phys_head[7]`（`exist_logit`）仅输入不可微布尔判断 `exist_prob > 0.20`，实测梯度恒为 `0.0`。
- **`Gen7.4` 物理设计（`[Hypothesis]`）**：
  - 将 `cap = 2048` 微批随机切片替换为**批不变、每事例分层采样的 Supervised Contrastive Loss（SupCon）**（Khosla et al., `arXiv:2004.11362`），从数学上根除微批大小对径迹嵌入监督覆盖率的耦合；
  - 在 WSD 稳态期对 `trk_mask` 与 `part_mask` 实施 **Gumbel-Sigmoid / Straight-Through 温度退火**（Jang et al., `arXiv:1611.01144`; Mask2Former, `arXiv:2112.01527`），同步修复 `part_phys_head[7]` 死梯度并消除初始化布尔悬崖；
  - 增加非重复槽位 NMS / 排斥正则抑制 `L-GATr` 的 `23.16` 槽重复激活，目标在全种子上将 `MIParT` `Front30 trk_ge2` 稳定抬升至 **`> 65%`** 且不损伤 `Front30 T@1%`。

### 3.3 前沿 3：`InBore` 粒子流加性能量分解（`HGPflow` 孤立 MIP 缪子门控）

- **物理与源码根因诊断（`[Fact]`）**：
  1. 在 `r11_dev_val` `eval_extended_scorecard.json` 的 `InBore_obs`（`N=52,761`，`muCC` 占主导）切片上，3 个 `Gen7.3-Ultra` 模型（及 `Gen7.2b`）一致存在系统性正偏置：**`eCC` 中位 $\hat{E}/E_{\text{vis}} = 1.0721–1.0784$**、**$\tau$ 中位 $\hat{E}/E_{\text{vis}} = 1.0911–1.1024$**；与此同时，同切片 `eCC` 的量能器可见占比仅 **`ecc_ecal_over_evis = 0.8318–0.8389`**（对比 `Front30/Interm150/ScintOnly` 的 `0.9679–1.0056`），直接证实约 **`16.5%`** 尾部电磁/强子簇射纵深穿出（rear longitudinal punch-through）进入 Magnet-0 与 Tracker 1–3。
  2. 源码验证（`train_phase1_wsd.py:425`，亦为 `#934` 审计 M5）：`e_cal_dep_tgt = torch.where(is_nonbore_mu | has_mu_obs, e_had_t + 2.0, e_vis_tgt)` 对一切满足 `has_mu_obs == True` 的 `InBore` 事例（含 `eCC` 穿出事件）均将量能器回归真值设为 `e_had_t + 2.0` 而丢弃了 $E_e$；同时 `energy_head` 在 `has_inbore_g7 == 1` 条件下习得 `muCC` 主导规则 $\hat{E}_{\text{cal}}^{\text{leak-corr}} + p_{\text{spec}}$，将尾部穿出电磁/$\pi^\pm$ 径迹的磁谱仪动量与量能器泄漏修正**双重计入（`+7.3%`）**。
- **`Gen7.4` 物理设计（`[Hypothesis]`）**：
  - 参照 HGPflow 粒子流加性守恒思想（`arXiv:2410.23236`），将 `energy_head` 重构为显式物理加性分解：
    $$\hat{E}_{\text{vis}} = \hat{E}_{\text{cal}} + \hat{E}_{\text{rear\_leak}}\!\left(f_{\text{st48..53}}\right) + g_{\text{iso\_mu}}\!\left(\text{IPT-Spec}\right) \cdot p_{\text{spec}}$$
    仅在孤立最小电离缪子（`g_iso_mu -> 1`）上开启 $p_{\text{spec}}$ 项，对高多重度尾部穿出簇射压制 $g_{\text{iso\_mu}} \to 0$ 并由 $\hat{E}_{\text{rear\_leak}}(f_{\text{st48..53}})$ 单独承担尾部泄漏修正；同步修正 `train_phase1_wsd.py:425` 中 `InBore eCC` 的量能器监督真值，目标将 `InBore eCC` 与 $\tau$ 的中位 $\hat{E}/E_{\text{vis}}$ 收敛至 **`1.00 ± 0.01`**。

### 3.4 前沿 4：跨体制温度对齐的全局 `s_tau` 似然比、Minor 审计项清理与 `Gen7.3-Medium` 缩放

- **物理与统计诊断（`[Fact]`）**：
  1. 在全部 3 个 `Gen7.3-Ultra` 跑次上，4-体制 OOF 温度在 `r10_dev_screen` 与 `r11_dev_val` 之间高度稳定：`Front30 ≈ 1.346–1.357`、`Interm150 ≈ 1.160–1.201`、`ScintOnly ≈ 1.244`、`InBore ≈ 1.357–1.369`（其中 `Front30 = 1.3572`、`ScintOnly = 1.2438`、`InBore = 1.3572` 在多组 `r10`/`r11` 间精确一致至 4 位小数），忠实对应 `--regime-oversample` 的分体制曝光倍数（`3× Front30`、`1.5× InBore`、`1× Interm/Scint`，零标签平滑下的置信度放大效应；Guo et al., `arXiv:1706.04599`）。
  2. `#934` / `#936` / `#942` 终审共记录了若干非阻断 Minor 工程项（均不阻塞 `Gen7.3-Ultra` 投产，适合统一于 `Gen7.4` 窗口清理）：`calorimeter_gen7.py` 单视图双层站空视图斜率（M1）、`cal_kin_vec_pred` 解析残差跳跃（M2）、上游反溅条 `dz` 钳位（M5）；`data_pipeline.py` `RegimeObservableOversampler` 同步 Gen7 体制路由（M3）；`gen7_fusion.py` `Flash-L-GATr` BF16 SDPA 在 `2.5 TeV` 极前向零矢量的闵可夫斯基点积精度（M3，改为 FP32 点积或光锥稳定化）；`ple_film_heads.py` NDIVE 离群门补齐 `|ndive_dz|` 判据（M5）；`train_phase2_tail.py` 非有限拒写返回值清理（m1）。
- **`Gen7.4` 物理与缩放设计（`[Hypothesis]`）**：
  - **温度对齐的跨体制全局似然比**：使用 `r10` 冻结分体制温度 $\mathbf{T}^*_{\text{r10}}$ 校准后的后验概率构造全局检验统计量 $s_\tau^{\text{cal}} = \log \frac{\hat{p}_\tau(\mathbf{T}^*_{\text{r10}})}{1 - \hat{p}_\tau(\mathbf{T}^*_{\text{r10}})}$（Cranmer et al., `arXiv:1506.02169`），防止高曝光体制（`T ≈ 1.36` 的 `Front30/InBore`）本底右尾在全局 `0.1% FPR` 门限处挤占低温度体制（`ScintOnly/Interm150`）的纯信号预算；
  - **宽深与架构协同缩放**：结合 Wave 1B `Gen7.3-Medium`（`~21M`）IsoFLOP 曲线与 `MIParT`（`arXiv:2407.08682`）+ `Flash-L-GATr`（`arXiv:2411.00446`）异构集成结果，在 `Gen7.4` 一次性合入全部 4 项物理前沿与 Minor 审计清理，经完整新子代理 `G6-Audit` 后启动新一轮受控评估。

---

## 4. 审计铁律、实验去混杂守则与封存解封阶梯

### 4.1 强制训练前审计红线（Hard Gate `G6-Audit`）

承接并强化 [05_controlled_experimental_roadmap.md](./05_controlled_experimental_roadmap.md) §0 与 [07_implementation_ready_technical_design.md](./07_implementation_ready_technical_design.md) §0：

1. **零上下文独立逐行审阅（零豁免）**：在任何源码编译、主分支合并、或向 HTCondor / Kubeflow 提交训练/评估作业之前，所有新增或修改的源码、YAML 配置、Shell Runner、Condor `.sub` 与 Kubeflow YAML **必须**由全新启动、零作者上下文的 **`gemini-4-neon-xhigh`** 独立审计代理执行 **Line 1 至 EOF 逐行审阅**，直接交叉核验 `Pinpoint_G4` 源码与兄弟模块；自动化单测是必要条件，但绝非充分条件。
2. **核心文件 SHA-256 强绑定（`26/26` `GEN6_CORE_AUDIT_FILES`）**：`Gate0SignoffVerifier`（`seal_and_governance.py:72–99`）强制校验全部 26 个核心文件（含 `silicon_gen7.py`、`calorimeter_gen7.py`、`gen7_fusion.py`）的实时磁盘 SHA-256 与 `git_sha`、`gate0_open_blockers == 0` 及 `G1–G7` 全绿；任何缺漏或字节篡改立即触发 `Gate0BlockerError` 阻断启动。
3. **双 PyTorch 回归与历史比特一致性**：每次涉及 `src/` 变更须双版本通过 `LCG_108_cuda`（PyTorch `2.7.1`, `95/95`）与 `LCG_106_cuda`（PyTorch `2.3.1`, `42/42`），并验证 `14/14` 历史 Gen6 YAML 与既有 `Gen7.3` YAML 的 `config_sha256()` 零意外变动。

### 4.2 `Gen7.3-Ultra` 实验去混杂与计算效率硬守则（更新自 `05` §2 Rules 1–6）

| 守则编号 | 强制执行规则 | 防范的混杂 / 工程故障 |
| :---: | :--- | :--- |
| **Rule 1** | **统一 NVIDIA `bf16` + `IEEE-FP64` 几何核 + 强制 `B=128x1` (`B_eff=128`)**：所有进入种子方差、`Gate 4` 与头对头架构比较的训练作业均须锁定 `GPUs_GlobalMemoryMb >= 38000`、`AllowBackfillSlot = false`，严禁降级 `B=64x2` 或 `B=16x8` | 杜绝 Stage 347 `16x8` FAMO/分母偏移与 `B=64x2` `cap=2048` 双倍对比学习覆盖混杂 |
| **Rule 2** | **AMD `MI100` (`ROCm fp16`) 严格精度隔离**：`MI100` 仅承担独立自监督表征扫描（`RankMe/erank`）、`StressGen6-Realistic` 与 `Dual Gate-A` 压测，**严禁混入 NVIDIA `bf16` `Gate 4` 均值/CV 统计** | 消除 Gen5 时期混算 `MI100 fp16` 与 `H100 bf16` 导致方差失真的历史缺陷 |
| **Rule 3** | **端到端独立种子 + 等曝光从头对照**：所有预训练对比（Phase-0C `8 ep` + Phase-1 `8 ep`）强制配对同分布 `16-ep` WSD 从头对照；$M=3/4$ 预训练种子须从第 0 步起独立初始化（验证预训练主干 SHA-256 两两不等） | 根除 Gen5 `n=2` 复用预训练主干伪造低方差及多曝光不公平对比 |
| **Rule 4** | **跨版本热启动明确隔离**：`gen72b_ultra_p0c_g7f_amd_s42/latest.pt` $\to$ `Gen7.3` 仅作为 C1 形状过滤迁移探针单独汇报，不进入 `bf16` `Gate 4` 统计 | 防止跨架构微调与跨精度初始化污染正式误差条 |
| **Rule 5** | **统一配对统计检验与零安全 PLR 口径**：`r11_dev_val`（`N=252,667`, `146 chunks`）主比较一律输出配对精确 McNemar、配对 DeLong、`2,000`-chunk 整群块自助法 95% CI 及零安全 HistFactory `quad_add` 8-nuisance E2E PLR | 消除单种子噪声与稀疏分箱 `log(1e-9)` 虚假壁垒（Stage 346 实证） |
| **Rule 6** | **高吞吐运行卫生与 Schedd 择优**：固定 `TORCHINDUCTOR_FX_GRAPH_CACHE=0`、`TRITON_LIBCUDA_PATH` 与 `/pool` 本地 NVMe 数据预拉取；`OMP_NUM_THREADS` 与 `request_cpus` 匹配；提交 HTCondor 前检查并记录最空闲兼容 `schedd`（如对比 `bigbird20/21`） | 防止编译缓存竞争、EOS 随机读 I/O 降速与长队列积压 |

### 4.3 五阶封存与单向解封治理阶梯（`seal_violations == 0`）

全程由内核钩子 `Gen6SealAuditGuard`（`seal_and_governance.py`）硬拦截执行，任何阶段均**严禁跨级读取或事后回退调参**：

```mermaid
flowchart TD
    L1["阶梯 1：G6-Audit Gate-0 准入\n独立新子代理 Line 1-EOF + 26/26 SHA-256\npre_train_audit_signoff.json (blockers == 0)"]
    L2["阶梯 2：开放训练与仅校准筛选\nTrain: r00..r09 (2,548,118) + r14 Pure-SSL (252,000, 0 真值列)\nScreen: r10_dev_screen (253,000) 拟合冻结全部后处理参数\n(Phase-2 best_r10, T*_r10, alpha*_r10, CARL, EB Pulls, Tong/CRC 切点)"]
    L3["阶梯 3：r11_dev_val 晋级门禁 (N=252,667, 零拟合样本外)\n9/9 PV Pulls | M=4 bf16 Gate 4 CV < 4.5% | Raw Gate 1 <= 0.05 & Gate 2 < 1.30\n2k Wilks & 1k Hermans SBC | StressGen6-Realistic PASS"]
    L4["阶梯 4：Pre-Holdout SHA-256 冻结 -> 一次性内部盲测\nClean Git (git_dirty=False) + gen73_pre_holdout_freeze_manifest.json\nverify_freeze_manifest + 人类显式授权 -> 单次前向 Gen6-Holdout-Int (r12 exc. Tune2k, 250k)\n零事后调参 | r13 exc. Tune6k 休眠备用 | r15 永久退役"]
    L5["阶梯 5：合作组论文 / TDR 终版单向解封 (研发期 0 解封开关)\nWritten PI / Collaboration Sign-Off 后严格按冻结权重单向执行:\nCal-A (r16..17) -> Cut-B (r18..19) -> Confirm (shards/100..149)"]

    L1 -->|SIGNED| L2
    L2 -->|FREEZE r10 CAL| L3
    L3 -->|FAIL: 严格回退 r <= 11 迭代| L2
    L3 -->|PASS + SHA-256 FREEZE + 人工授权| L4
    L4 -->|PASS + 书面合作组批复| L5
```

| 治理阶梯 | 涉及数据分区与精确规模（`[Fact]`） | 允许操作与冻结物 | 硬阻断与零容忍门禁 |
| :---: | :--- | :--- | :--- |
| **阶梯 1（Gate-0）** | 源码与配置（`0` 数据读取） | 独立 `gemini-4-neon-xhigh` 审阅 + 签署 `pre_train_audit_signoff.json` | `gate0_open_blockers == 0`、`26/26` 核心文件 SHA-256 匹配、`95/95 + 42/42` 单测全绿 |
| **阶梯 2（Train $\to$ `r10`）** | `r00..r09` (`2,548,118`, `53.59 GB`) + `r14` (`252,000`, `0` 真值列) $\to$ `r10` (`253,000`) | 仅在 `r00..r09`（+ `r14` 无标签 SSL）计算主干梯度；仅在 `r10` 拟合冻结 Phase-2 `best_r10`、$\mathbf{T}^*_{\text{r10}}$、$\alpha^*_{\text{r10}}$、`CARL`、`EB Pulls` 与 `Tong/CRC` 切点 | 严禁任何主干梯度反传触及 `r >= 10`；`r14` 物理 `truth_columns_count == 0` |
| **阶梯 3（`r11_dev_val`）** | `r11_dev_val` (`252,667`, `146 chunks`) | 零拟合直接套用阶梯 2 冻结参数执行全套物理、校准、统计闭合与 `StressGen6-Realistic` 评估 | `9/9 PV Pulls`、`M=4 bf16 Gate 4 CV < 4.5%`、ATLAS `raw Gate 1 <= 0.05` & `raw Gate 2 < 1.30`、`2k` Wilks (`KS p > 0.05`)、`1k` Hermans SBC (`max_err <= 0.030`)、`Dual Gate-A == 0.0`；未达标一律仅在 `r <= 11` 迭代 |
| **阶梯 4（`r12` 单次盲测）** | `Gen6-Holdout-Int` (`r12 \setminus \text{Tune2k}`, `250,000`)；`r13 \setminus \text{Tune6k}` 锁存；`r15` 永久退役 | 干净工作树（`git_dirty == False`）生成 `gen73_pre_holdout_freeze_manifest.json`，经 `verify_freeze_manifest` 与**人类显式授权**后执行**唯一一次**前向推理 | 解封后绝对禁止回退调参；若发现异常如实报告诊断并保持结果不可篡改 |
| **阶梯 5（合作组终审）** | `Cal-A (r16..17)` $\to$ `Cut-B (r18..19)` $\to$ `Confirm (shards/100..149)` | 在整个 `Gen7.3`/`Gen7.4` 研发周期内 `Gen6SealAuditGuard` **零解封开关永久硬锁**；仅在 `r12` 通过且获合作组/PI 书面批复后，按冻结权重严格单向执行 `Cal-A`（终版 LR/nuisance 标定）$\to$ `Cut-B`（终版 NP/CRC 临界切点锁定）$\to$ `Confirm`（一次性盲测 $Z_{0,\text{sys}}^{2\text{t}}$） | 研发全期 `seal_violations == 0`；任何违禁读取立即作废对应实验分支 |
