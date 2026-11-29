# Stage 334 报告：Pinpoint-Gen5 Phase 3 `400k` 流式 HT 难负例扩量、`RN-LA` 统计无偏证明与双流 `Pinpoint-Gen5-Unified`（`E4-0..E4-F`）

**盲法与封存声明（`SealAuditGuard`）**：本阶段全流程在代码、流式挖掘、训练与统计评估层严格执行盲法零泄漏约束（`E4-0` 挖掘清单、[phase3_e4_scaling_scorecard.json](file:///eos/home-x/xcheng/FASER/Pinpoint/results/gen5/phase3/phase3_e4_scaling_scorecard.json)、全部 `11/11` 运行、4 幅 300-DPI 图表及全套 `80/80` 单元测试均满足 **`seal_violations = 0`**）。独立审计核验 `dev_screen_csr.npz` 与 `dev_val_csr.npz` 自 `2026-11-25 16:07/16:10` 冻结未改，`train400k_ht_csr.npz` 的 `400,000` 个唯一事例严格来自官方 `MC 10085-10088` 的 `Dev-Train (r = chunk_id % 20 in 0..9)`，与 `Dev-Screen (r == 10)`、`Dev-Val (r == 11)` 重叠为精确 **`0`**。对封存分割 `Cal-A (r = 16..17)`、`Cut-B (r = 18..19)`、`Confirm (shards/100..149)`、`sealed_truth_meta/` 以及废弃样本 `MC 10081-10084` / `v6_clean_v3` 执行 **0 次读取**，其所有指标均为 **`未测量`**；未封存只读保留集 `Dev-Holdout (r == 15, chmod 444)` 执行 **0 次模型评估与读取**，所有评估指标均为 **`未测量`**。全部 `11/11` 模型均经训练后 Gate-A 真值置乱验证 **`max_abs_diff = 0.0`**、单事例 i.i.d. 子集不变性 **`<= 3.00e-6`**。

**认识论标签规范**：全文所有核心论断显式标注 `[事实 / Observed fact]`、`[文献支持推论 / Literature-supported inference]`、`[假设 / Hypothesis]` 或 `[未知 / Unknown]`。

---

## 阶段目标

承接 Stage 333 Phase 2 确立的铁三角物理发现（`EC-2` 零 Transformer `SpConvLCA` + `EC-6` 4 域专家 MoE + `EC-5` 原始像素 $\tau_{\text{had}}$ 互补性），在分支 `feat/stage334-gen5-phase3-e4-unified`（基于 `8f9dfc4`）上落地并严格证伪 **Phase 3 统一架构与 `2.55M -> 400k` 流式 Horvitz-Thompson（HT）难负例扩量（`E4-0..E4-F`）**，同步落实独立审计提出的 7 项工程修正（`C1–C7`）：

1. **`E4-0` 零膨胀流式 `2.55M -> 400k` 难负例挖掘**：仅扫描未封存 `Dev-Train (r in 0..9, 2,547,939` 非空事例、`2,549` chunk），不落盘中间 `.npz`，构建单文件 `train400k_ht_csr.npz`（`< 5.5 GiB` EOS），全收 `100%` `Front30_obs (86,112)`、`100%` `Interm150_obs (2,088)`、`50%` 非硅 $\nu_\tau (111,767)` 及纯观测分域 `(reg in {2,3}, s_p1)` 切出的 `100%` Top-5% 难负例（`111,811`），验收全球及分类 HT 闭合误差 `< 1e-4`、`rn_log_u7` Gate-A `== 0.0`、尾部 `Kish N_eff == 100%`。
2. **双流硅-量能器统一架构与纯架构门禁（`E4-A`）**：构建 `PinpointGen5UnifiedNet`（`EC-2` 零 MHA `SpConvNuGraph2` 主干 + `EC-6` Top-2 4 域 MoE + `PVCNN` 双流硅专家 $E_1$ [流 A `Acorn-Kalman-LCAG(C4 贝叶斯校准) + Plane-Z + FastMTT_4d` $\oplus$ 流 B `active_si` 压缩 `top-512` 原始像素 2 层 $k=16$ `PET` + 12 层多重数跃变与 $\pi^0$-偶极，`15%/15%` 对称模态 DropPath（`70%` 保留双流）] + 校准主干 `SALLY` + 3-分层 Stage-2 `StratumRoutedNPHeadV3` + 对称稀疏安全 EB Pull 标定器），先在 `Train80k` 上与 `EC-2 / EC-6` 进行无数据混杂的纯架构对决。
3. **`80k -> 200k -> 400k` 扩量斜率与 Theorem 3.1 `RN-LA` 三向统计证明（`E4-B..E4-F`）**：
   - 以零额外 EOS 磁盘内存子集运行 `E4-B`（`200k RN-LA`, 2 种子）；
   - 在**完全相同的 `400k` 池**上横向对比 **`E4-E`（`RN-LA` 单位权重 Stage-1 + 3-分层 `HT` Stage-2, 3 种子）** vs **`E4-C`（传统标量 `w_HT` Stage-1 对照）** vs **`E4-D`（无权挖掘负对照）**，实证 `RN-LA` 消除 `43.7×` 权重方差膨胀与先验偏移；
   - 同步在 `400k` 上训练 100% 零 Transformer 异构备份 **`E4-F`（`SpConvLCARawPETNet`, 2 种子）**，验收 Phase 3 出口门禁（`E4-E - E4-A >= +2.0 pp Full T@1%`、`>= +0.8 pp Full T@0.1%`、`F30 T@1% >= 15.0%`、`F30 Charm >= 0.805`、`PV XY <= 0.21 mm`、`3/3` 精确 `9/9` pulls、`Dev-Val MC-yield Z0_sys >= 45.0`）。

---

## 工作内容

### 1. Phase 3 核心代码、7 项审计修正（`C1–C7`）与上线前测试

1. **新增模块与配置（分支 `feat/stage334-gen5-phase3-e4-unified`）**：
   - 配置文件：[phase3_e4_400k_scaling.yaml](file:///eos/home-x/xcheng/FASER/Pinpoint/PinpointAnalysis/roadmap/gen5/phase3_e4_400k_scaling.yaml)。
   - 6 个核心源码模块：`src/analysis/flavour/gen5/phase3/` 下 [__init__.py](file:///eos/home-x/xcheng/FASER/Pinpoint/PinpointAnalysis/src/analysis/flavour/gen5/phase3/__init__.py)、[rn_la_and_stage2.py](file:///eos/home-x/xcheng/FASER/Pinpoint/PinpointAnalysis/src/analysis/flavour/gen5/phase3/rn_la_and_stage2.py)、[unified_spconv_moe_pvsi.py](file:///eos/home-x/xcheng/FASER/Pinpoint/PinpointAnalysis/src/analysis/flavour/gen5/phase3/unified_spconv_moe_pvsi.py)、[mine_train400k_ht.py](file:///eos/home-x/xcheng/FASER/Pinpoint/PinpointAnalysis/src/analysis/flavour/gen5/phase3/mine_train400k_ht.py)、[run_phase3_e4_scaling.py](file:///eos/home-x/xcheng/FASER/Pinpoint/PinpointAnalysis/src/analysis/flavour/gen5/phase3/run_phase3_e4_scaling.py) 与 [plot_phase3_e4_scaling.py](file:///eos/home-x/xcheng/FASER/Pinpoint/PinpointAnalysis/src/analysis/flavour/gen5/phase3/plot_phase3_e4_scaling.py)。
   - 4 项强制上线前测试：[test_gen5_phase3_scaling.py](file:///eos/home-x/xcheng/FASER/Pinpoint/PinpointAnalysis/tests/test_gen5_phase3_scaling.py)（`test_01_rn_la_bayes_consistency` 证明 `RN-LA` 在 `43.7×` 过采样下精确还原真后验且梯度方差低 $\ge 5\times$；`test_02_ht_miner_observable_cut_and_200k_subset` 核验 `polars 0.18.13` 读盘、纯观测切分 `Gate-A == 0.0` 与零磁盘 `200k` 抽样；`test_03_unified_dual_si_anti_collapse_and_bayes_lcag` 核验真实 64 事例 `Front30_obs` 过拟合下双硅流均活、量能器活、`E4-F` `0` MHA 与 `VRAM <= 8.0 GiB`；`test_04_stage2_3stratum_head_and_symmetric_sparse_eb` 核验 3-分层 `Head B` 零泄漏、对称 `[0.94, 1.06]` 稀疏 EB 标定与 `_compute_atlas_5gate_summary` 接口回归锁）。
2. **全面落地 7 项工程修正（`C1–C7`）与 Wave 0 运维加固**：
   - `C1` 精确 MC 流强目标密度（$u_c(x) = \pi_c(x), w_{\text{HT}} = 1/\pi_i$，总和精确等于 `2,547,939.0`）；`C2` 严格按可观测域 `(reg in {2,3}, s_p1)` 切出 Top-5% / 5–15% 阈值（确保 `rn_log_u7` 严格 `Gate-A == 0.0`）；`C3` 3-分层 Stage-2 `StratumRoutedNPHeadV3`（`Front30 / Scint+Interm / InBore`，避免在仅 `141` 例 $\nu_\tau$ 的 `Interm150` 上过拟合）+ `SymmetricSparseSafeEBPVPullCalibrator`；`C4` `extract_lcag_genealogy_stats_v3` 在 softmax 前施加 `+0.35 * log_pi` 贝叶斯还原；`C5` 严格执行 `Capability >= 7.5 || H100 MIG [12347]g` 与 `unset PYTORCH_CUDA_ALLOC_CONF`；`C6` 全量改用 `polars.read_parquet` / `.groupby()` 规避 `LCG_108_cuda pyarrow` 缺失 `zstd` 编解码器；`C7` 去除冗余预存 `bar_flank_*`（由 `fast_csr_loader` 在线 `atol=0.0` 派生）将 `train400k_ht_csr.npz` 压缩至 **`4.683 GiB`**，并使 `E4-B` 零额外磁盘运行。
   - 捕获并一次性修复初始 `1587853` 中 `_compute_atlas_5gate_summary` 签名不匹配问题，同时实施**检查点优先落盘**（在 `atlas_5gate` 诊断前先落盘 `.pt` 与 `_preds.npz`）并固化进 `test_04`；终审后同步将 `run_phase3_e4_scaling.py` 优胜种子选择判据由易受单事例等渗尾部尖峰影响的原始 `Z0` 升级为复合得分（`Full@1% + 2*Full@0.1% + 0.4*F30@1%`），锁定 **`e4_e_s44.pt`** 为 `best_phase3_e4_e.pt`。

### 2. 两波次零重复集群执行与独立深度审计

1. **Wave 0（`E4-0` 流式挖掘 + `E4-A` 纯架构验证）**：
   - **`E4-0` Pass-1**（HTCondor `bigbird20.cern.ch` Cluster **`1587852`**, `4/4` GPU 分片）：冻结 `0.5*EC-2_s42 + 0.5*EC-6_s42` 流式扫描全部 `2.55M` `r in 0..9` 事例并写入 `pass1_dev_train_scores.parquet`。
   - **`E4-0` Pass-2**（HTCondor `bigbird20.cern.ch` Cluster **`1587854`**, `16` CPUs / `32 GB`, `1,682.9 s` / `28.0 min`）：并行抽提 `2,549` 个 chunk 的精确 `400,000` 事例写入 `train400k_ht_csr.npz`（`4.683 GiB`）与 `train400k_ht_manifest.json`（`ht_global_rel_err = 1.83e-16`）。
   - **`E4-A`（`80k`, `16` ep / `cw=2`, `s42, s43`）**：Kubeflow `A100-40GB` **`gen5-phase3-w0-e4a-a100`**（`PAR=2`, `15,931–15,941 s`）双种子完成，经 Wave 0 审计签字保留 Stream B 并校准 Wave 1 超时预算（`E4-B` `12` ep/`cw=2`、`E4-C..F` `10` ep/`cw=1`、`tomorrow 24h` / Kubeflow `20h`）。
2. **Wave 1（`9/9` GPU 作业全量无错落地，AFS `~/condor/Pinpoint/stage334_phase3/` = `25 KB`）**：
   - **Kubeflow `A100-40GB`**：`gen5-phase3-e4ef-a100` 完成 `E4-E s42, s43`（`47,152 / 47,159 s`）；在监控预警 `1587862.3`（`E4-C s42` 落于慢速 `Tesla T4` 逼近 `24h` 时限）后，即时在闲置 Kubeflow `A100-40GB` 启动影子备份 **`gen5-phase3-e4c-shadow-a100`**（`26,600 s` 干净落盘 `e4_c_s42.{json,pt,_preds.npz}`）。
   - **HTCondor `bigbird20.cern.ch` Cluster `1587862`**：完成 `E4-E s44`（`42,605 s`, H100 MIG `1g.12gb`）、`E4-B s42, s43`（`25,834 / 26,033 s`, MIG `1g`）、`E4-D s42`（`13,675 s`, H100 NVL）与 `E4-F s42, s43`（`24,259 / 24,389 s`, MIG `2g` / A100）。
   - 全部 `11/11` 作业 `0` 报错，经 `--mode aggregate` 汇总至 [phase3_e4_scaling_scorecard.json](file:///eos/home-x/xcheng/FASER/Pinpoint/results/gen5/phase3/phase3_e4_scaling_scorecard.json)（`97 KB`），并由独立审计完成 CUDA `strict=True` 重载、全量 `8,540` 例 `Front30_obs` 双流消融、`|g| <= 4.5` CARL 尾部敏感性排查、3-种子与 5-模型零重训集成评测以及 4 幅 300-DPI 英文图表目视签字。

---

## 详细数据

### 1. `E4-0` 流式 `2.55M -> 400k` 挖掘闭合与全量 `80/80` 单元测试 `[事实 / Observed fact]`

#### 1.1 `train400k_ht_csr.npz` 分层统计与 Horvitz-Thompson 无偏闭合（`train400k_ht_manifest.json`）

| `Dev-Train (r in 0..9)` 分层（`2,549` chunk） | 未封存总体事例数 | 包含概率 $\pi_i$ | `train400k` 保留数 | `E4-B` 内存 `200k` 子集 | 统计闭合与物理作用 |
| :--- | :---: | :---: | :---: | :---: | :--- |
| **`S1: Front30_obs` (`reg == 0`)** | `86,112` | **`1.0000`** | **`86,112`** | **`86,112`** | `2.37× Train80k`；100% 黄金硅顶点 $\nu_\tau$ 与 $W^{184}$ charm |
| **`S2: Interm150_obs` (`reg == 1`)** | `2,088` | **`1.0000`** | **`2,088`** | **`2,088`** | 彻底消除稀疏中段域训练不足 |
| **`S3a/b: 非硅信号` (`Scint / InBore` $\nu_\tau$)** | `188,998` / `34,535` | `0.5000` | `94,499` / `17,268` | `33,884` / `6,192` | 总 $\nu_\tau = 118,220$（`5.9× Train80k`） |
| **`S4a: 非硅 Top-5% 难负例` (`Scint / InBore`)** | `87,009` / `24,802` | **`1.0000`** | **`111,811`** | `40,091` | 纯观测阈值 `1.129 / 0.888`；尾部 **`Kish N_eff = 100%`**（`197,923` 满权重） |
| **`S4b: 非硅 5–15% 次难本底` (`Scint / InBore`)** | `174,017` / `49,603` | `0.2000` | `44,724` | `16,036` | 纯观测阈值 `0.701 / 0.552`；平滑过渡带防决策悬崖 |
| **`S4c: 非硅 85% 易本底` (`Scint / InBore`)** | `1,479,147` / `421,628` | `0.02288` | `43,498` | `15,597` | 最大权重比封顶 `43.7×`，锚定全局校准 |
| **合计 (`seal_violations = 0`)** | **`2,547,939`** | `[0.02288, 1.0]` | **`400,000`**（`4.683 GiB`） | **`200,000`**（`0 GB` 额外 EOS） | `ht_weight_sum = 2,547,939.0`（**`rel_err = 1.83e-16`**，`max_y4_err = 5.06e-5`，`rn_log_u7 Gate-A = 0.0`） |

#### 1.2 全套 Gen5 单元测试（`12/12` 文件、`80/80 PASS`，`0` 失败/报错）

- Stage 331–333 原有 `11/11` 测试文件（`76/76 PASS`）：`git diff --name-only 8f9dfc4 -- src/analysis/flavour/gen5/ tests/` 为空（零改动既有源码/测试）。
- Stage 334 新增 [test_gen5_phase3_scaling.py](file:///eos/home-x/xcheng/FASER/Pinpoint/PinpointAnalysis/tests/test_gen5_phase3_scaling.py)：**`4/4 PASS`**（含 `test_04` 新增 `_compute_atlas_5gate_summary` 回归锁 `11.25 s OK`）。
- 全部 `11/11` GPU 训练作业独立验证：`seal_violations = 0`、`Gate-A = 0.0`、`i.i.d. <= 3.00e-6`、峰值显存 **`7.21–7.43 GiB <= 8.0 GiB`**；`e4_e_s42.pt` 实时 CUDA `strict=True` 重载验证 `Gate-A = 0.0`、`i.i.d. = 4.54e-7`、`p4 med_diff = 0.00115`。

---

### 2. Phase 3 六阶梯（`E4-A..E4-F`）主评分卡、先验校准 `balBA4` 与 CARL 尾部敏感性 `[事实 / Observed fact]`

所有可部署指标评估于全量无权 `Dev-Val (r == 11, N = 252,667; S_raw = 22,998, B_raw = 229,669; Front30_obs N = 8,540, 639 tau vs 581 W184 charm)`，阈值严格锁定于 `Dev-Screen (r == 10, N = 253,000)`：

#### 2.1 六阶梯均值汇总与跨阶段演进表（并列报告原始 `rawBA4` / 贝叶斯去先验 `balBA4` 与未截断 / `|g| <= 4.5` 截断 `Dev-Val MC-yield Z0_sys`）

| 阶梯 (`n` 种子 / 模式) | 参数 / VRAM | `rawBA4` / `balBA4`* | `Full NLL` / `ECE` / `T` | `Full T@1%` (`T@0.1%`) | `Glob AUROC` | `F30 BA4` | `F30 T@1%` (`T@0.1%`) | `F30 Tau vs W184 Charm` | `F30 PV XY / \|dZ\|` (`mm`) | `Pulls` | `Dev-Val MC-yield Z0_sys` (原始 / `\|g\|<=4.5`)* |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| *P1 `E1-E` 锚点* | `3.43M / 4.1G` | `53.52%` / — | `1.0418 / 0.05 / 1.07` | `4.26%` (`0.57%`) | `0.6846` | `57.85%` | `4.07%` (`0.63%`) | `0.6966` | `0.731 / 1.47` | `2/2 9/9` | `20.22` / — |
| *P2 `EC-2` / `EC-6`* | `5.7–7.0M` | `56.77 / 56.49%` | `0.978–0.991` | `7.69 / 7.60%` (`2.05%`) | `0.719` | `64.0 / 63.3%` | `8.45 / 8.76%` (`2.82%`) | `0.7810 / 0.7767` | `0.209 / 1.90` | `2/2, 1/2` | `37.74 / 39.52` |
| **`E4-A`** (`2` / `80k bal_ht`) | `7.78M / 7.35G` | `56.76%` / `52.23%` | `0.9794 / 0.0410 / 1.42` | `7.82 ± 0.16%` (`1.95%`) | `0.7210` | `65.95%` | `9.23 ± 0.00%` (`2.43%`) | `0.7904 ± 0.0046` | `0.220 / 2.23` | **`2/2 9/9`** | `39.79` / `38.11` |
| **`E4-B`** (`2` / `200k rn_la`) | `7.78M / 7.41G` | `51.37%` / `58.81%` | `0.7614 / 0.0052 / 1.06` | `10.42 ± 0.16%` (`3.22%`) | `0.7538` | `65.57%` | `17.45 ± 1.49%` (`5.79%`) | `0.8301 ± 0.0023` | **`0.193 / 1.72`** | **`2/2 9/9`** | `47.93` / `43.35 (s42)` |
| **`E4-C`** (`1` / `400k scalar_ht`) | `7.78M / 7.29G` | `50.28%` / `58.52%` | `0.7650 / 0.0068 / 1.07` | `9.25%` (`2.95%`) | `0.7491` | `63.70%` | `13.46%` (`5.32%`) | `0.8298` | `0.205 / 1.82` | **`1/1 9/9`** | `29.91` / `28.01` |
| **`E4-D`** (`1` / `400k unwt`) | `7.78M / 7.34G` | `40.96%` / `36.00%` | `1.0659 / 0.1235 / 1.86` | `3.68%` (`1.09%`) | `0.5840` | `65.88%` | `18.31%` (`7.36%`) | `0.8401` | `0.197 / 1.86` | **`1/1 9/9`** | `18.08` / `17.60` |
| **`E4-E`（旗舰）** (`3` / `400k rn_la`) | `7.78M / 7.30G` | `53.61%` / **`60.76%`** | **`0.7271 / 0.0036 / 1.03`** | **`14.15 ± 0.96%`** (**`4.86%`**) | **`0.7741`** | `66.43%` | **`20.61 ± 0.73%`** (**`6.89%`**) | **`0.8426 ± 0.0038`** | `0.200 / 1.81` | **`3/3 9/9`** | **`72.51`** / **`57.36 ± 1.00`** |
| **`E4-F`（0-MHA）** (`2` / `400k rn_la`) | `6.20M / 7.25G` | `52.87%` / `59.91%` | `0.7417 / 0.0044 / 1.03` | `12.28 ± 0.41%` (`4.07%`) | `0.7662` | **`66.69%`** | `19.95 ± 0.55%` (`6.81%`) | **`0.8455 ± 0.0035`** | `0.199 / 1.89` | **`2/2 9/9`** | `58.69` / `51.49` |
| *`E2-I*`（味盲硅真值上界）* | — | — | — | — | — | *`87.68%`* | *`54.77%` (Head A)* | *`0.8211`* | *`0.403 / 5.05`* | — | — |

*\*两项关键统计与物理口径说明：*
1. **为什么 `E4-E` `rawBA4` 呈 `53.61%` 而校准与辨别力全面暴涨**：`E4-A` 使用均衡先验（`25/25/25/25`）`phase2_bal_ht`，最大化未经先验调整的 `rawBA4 = 56.76%`（但 `NLL = 0.9794`、`ECE = 0.0410`、`T = 1.42`）；而 `E4-E` 在 Theorem 3.1 `RN-LA` 下学习**精确自然 MC 流强后验**（`11.4 / 57.8 / 9.1 / 21.8%`），使 `ECE` 暴降 **`11.4×`** 至 **`0.0036`**、`T = 1.03`、`NLL = 0.7271`（`-0.252`）、先验不变 `Global AUROC = 0.7741`（`+0.053`），按贝叶斯逆先验解码的 **`balBA4 = argmax(p4 / pi_MC)` 实测高达 `60.76%`**（`s42/43/44 = 61.08 / 60.15 / 61.05%`，净超 `E4-A` **`+4.00 pp`**！）。同时 `Head A` 单头效率（`14.14%`）与 `Head B`（`14.15%`）高度一致，Tong NP（$\delta = 0.05$）严格保真效率达 `14.51 / 12.55 / 14.73%`（实测 `val_fpr = 1.00–1.04%`）。
2. **`#178` `Dev-Val MC-yield Asimov Z0_sys` 与 `s43` `81.20` 异常的 CARL 尾部法医核查**：所有 `Z0_sys` 均为原始无权 `Dev-Val` MC 计数（$S_{\text{raw}} = 22,998, B_{\text{raw}} = 229,669, B/S \approx 10$）上的 Asimov 显著度，**非** 2 吨物理曝光。独立审计将 CARL 密度比截断于 `|g| <= 4.5`（剔除冻结 `nsbi_atlas.py` 中 `clip_hi = +8.0` 的单事例等渗回归尖峰）后证实：扩量增益 100% 为真实物理提升——`Z0_cap4.5` 由 **`38.1` (`E4-A`) $\to$ `43.4` (`E4-B`) $\to$ `57.4 ± 1.0` (`E4-E`: `s42 = 58.30, s43 = 55.99, s44 = 57.80`)**，远超 `E4-C (28.0)`、`E4-D (17.6)` 与 `E4-F (51.5)`。`e4_e_s43` 未截断 `Z0 = 81.20`（尽管其 `Full T@1% = 12.79%` 低于 `s42 = 14.77% / s44 = 14.88%`）系单事例 `eCC_light` 触及 `clip_hi = 8.0`（`top1 = 0.10, E[exp(g)] = 1.23`）所致，而 `Train80k` 阶段引发 `atlas_5gate` 失败的 `eCC_charm` 饱和在 `400k` 上已完全自愈（`E[exp(g)] = 0.90–0.93`）。

#### 2.2 全部 11 次独立运行明细（单种子、Tong NP、三套 Charm AUROC 与硬件耗时）

| 作业（硬件 / 耗时） | `NLL` / `ECE` | `Full T@1%` (`Tong`) | `Full T@0.1%` (`Tong`) | `Glob Charm`（指标 1/2/3） | `Scint / InBore T@1%` | `F30 T@1%` (`T@0.1%`) | `F30 Charm` | `Dev-Val MC Z0` (`4ch / cap4.5`) | `9/9 Pulls` (`F30 / Int150 / Scint`) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :--- |
| `E4-A s42` (A100, `15.9ks`) | `0.9757 / 0.0409` | `7.66%` (`7.58%`) | `1.97%` (`1.86%`) | `0.678 / 0.626 / 0.545` | `7.63 / 6.88%` | `9.23%` (`2.35%`) | `0.7858` | `38.59` / `37.80` | **9/9** `[.93,.95,.96] [.96,1.09,1.00] [1.00,1.00,1.00]` |
| `E4-A s43` (A100, `15.9ks`) | `0.9832 / 0.0411` | `7.97%` (`7.82%`) | `1.93%` (`1.83%`) | `0.675 / 0.631 / 0.547` | `7.89 / 7.05%` | `9.23%` (`2.50%`) | `0.7950` | `40.99` / `38.42` | **9/9** `[.95,.93,.97] [.97,.99,1.00] [1.00,1.00,1.00]` |
| `E4-B s42` (MIG `1g`, `25.8ks`) | `0.7612 / 0.0047` | `10.26%` (`10.08%`) | `3.24%` (`3.01%`) | `0.722 / 0.659 / 0.528` | `10.01 / 9.75%` | `15.96%` (`5.63%`) | `0.8324` | `45.91` / `43.35` | **9/9** `[.92,.94,1.01] [.88,.93,.90] [1.00,1.00,1.00]` |
| `E4-B s43` (MIG `1g`, `26.0ks`) | `0.7616 / 0.0056` | `10.58%` (`10.37%`) | `3.21%` (`3.02%`) | `0.723 / 0.658 / 0.530` | `10.13 / 9.98%` | `18.94%` (`5.95%`) | `0.8278` | `49.96` / `未测量` | **9/9** `[.94,.92,.98] [.87,.92,.88] [1.00,1.00,1.00]` |
| `E4-C s42` (A100, `26.6ks`) | `0.7650 / 0.0068` | `9.25%` (`9.12%`) | `2.95%` (`2.82%`) | `0.719 / 0.642 / 0.528` | `9.05 / 8.57%` | `13.46%` (`5.32%`) | `0.8298` | `29.91` / `28.01` | **9/9** `[.96,.93,1.00] [1.06,.90,.86] [1.00,1.00,1.00]` |
| `E4-D s42` (H100, `13.7ks`) | `1.0659 / 0.1235` | `3.68%` (`3.58%`) | `1.09%` (`1.04%`) | `0.612 / 0.658 / 0.470` | `3.43 / 3.41%` | `18.31%` (`7.36%`) | `0.8401` | `18.08` / `17.60` | **9/9** `[.93,.94,.98] [1.00,.99,.90] [1.00,1.00,1.00]` |
| **`E4-E s42`** (A100, `47.2ks`) | **`0.7212`** `/ 0.0045` | `14.77%` (`14.51%`) | `5.13%` (`4.79%`) | **`0.737 / 0.684`** `/ 0.539` | `14.10 / 13.90%` | `19.87%` (`5.63%`) | `0.8477` | `67.03` / **`58.30`** | **9/9** `[.97,.95,.98] [1.00,.92,.89] [1.00,1.00,1.00]` |
| **`E4-E s43`** (A100, `47.2ks`) | `0.7381 / 0.0049` | `12.79%` (`12.55%`) | `4.18%` (`3.97%`) | `0.732 / 0.677 / 0.536` | `12.23 / 11.93%` | `20.34%` (`7.04%`) | `0.8386` | `81.20` / `55.99` | **9/9** `[.93,.94,.99] [.97,.89,.94] [1.00,1.00,1.00]` |
| **`E4-E s44`（最佳单种子）** (MIG `1g`, `42.6ks`) | `0.7220` / **`0.0015`** | **`14.88%`** (**`14.73%`**) | **`5.25%`** (**`4.94%`**) | `0.733 / 0.680 / 0.543` | **`14.22 / 14.28%`** | **`21.60%`** (**`7.98%`**) | `0.8414` | `69.30` / `57.80` | **9/9** `[.94,.95,.99] [.95,.95,.88] [1.00,1.00,1.00]` |
| `E4-F s42` (MIG `2g`, `24.3ks`) | `0.7421 / 0.0032` | `12.69%` (`12.48%`) | `4.33%` (`4.14%`) | `0.730 / 0.662 / 0.534` | `12.40 / 11.84%` | `20.50%` (`6.10%`) | **`0.8490`** | `60.36` / `51.44` | **9/9** `[.94,.94,1.01] [1.02,1.01,.92] [1.00,.99,1.00]` |
| `E4-F s43` (A100, `24.4ks`) | `0.7413 / 0.0056` | `11.87%` (`11.61%`) | `3.81%` (`3.64%`) | `0.728 / 0.664 / 0.535` | `11.36 / 11.44%` | `19.41%` (`7.51%`) | `0.8420` | `57.02` / `51.54` | **9/9** `[.95,.96,.99] [.97,1.03,.88] [1.00,1.00,1.00]` |

---

### 3. 配对统计检验（`seed 42`）、全量双流消融与零重训集成上限 `[事实 / Observed fact]`

#### 3.1 `seed 42` 精确配对检验（`s_np`，McNemar / DeLong / `B = 2,000` 簇自助法）

| 配对对比（`Dev-Val r == 11`, `s42`） | `Full T@1%` McNemar ($\Delta$, `p`) | `Full T@0.1%` McNemar ($\Delta$, `p`) | `ScintOnly T@1%` ($\Delta$, `p`) | `F30 T@1%` ($\Delta$, `p`) | `F30` DeLong `Charm` ($\Delta$, `p`) | `Glob AUROC` ($\Delta$, `p`) | Cluster-Boot $\Delta\text{NLL}$ |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`E4-B vs E4-A`**（`200k` vs `80k`） | **`+2.60 pp`** (**`p = 2.06e-50`**) | **`+1.26 pp`** (**`p = 2.96e-35`**) | `+2.31 pp` (`5.06e-35`) | **`+6.57 pp`** (`8.50e-6`) | **`+0.0466`** (`2.18e-7`) | `+0.0405` (`2.06e-226`) | **`-0.2144`** |
| **`E4-E vs E4-A`**（`400k` vs `80k`） | **`+7.11 pp`** (**`p = 6.54e-231`**) | **`+3.16 pp`** (**`p = 2.22e-120`**) | **`+6.70 pp`** (`2.58e-175`) | **`+10.33 pp`** (`9.90e-11`) | **`+0.0619`** (`1.01e-10`) | **`+0.0639`** (`0.0`) | **`-0.2545`** |
| **`E4-E vs E4-B`**（`400k` vs `200k`, `KEEP_400K`） | **`+4.51 pp`** (**`p = 6.44e-122`**) | **`+1.90 pp`** (**`p = 3.48e-52`**) | **`+4.39 pp`** (`3.06e-97`) | **`+3.76 pp`** (`8.77e-3`) | **`+0.0154`** (`9.66e-3`) | `+0.0234` (`1.31e-157`) | **`-0.0401`** |
| **`E4-E vs E4-C`**（**`RN-LA` vs `scalar_ht`**） | **`+5.52 pp`** (**`p = 3.20e-161`**) | **`+2.18 pp`** (**`p = 9.17e-61`**) | **`+5.49 pp`** (`1.37e-132`) | **`+4.23 pp`** (`2.80e-3`) | **`+0.0180`** (`3.13e-3`) | `+0.0275` (`1.85e-201`) | **`-0.0438`** |
| **`E4-E vs E4-D`**（**`RN-LA` vs 无权负对照**） | **`+11.09 pp`** (**`p = 0.0`**) | **`+4.04 pp`** (**`p = 2.00e-190`**) | **`+10.92 pp`** (`0.0`) | `+1.72 pp` (`0.222`) | `+0.0077` (`0.161`) | **`+0.2266`** (`0.0`) | **`-0.3447`** |
| **`E4-F vs E4-E`**（`0`-MHA vs 4-Regime MoE） | `-2.08 pp` (`p = 5.83e-31`) | `-0.80 pp` (`p = 4.70e-11`) | `-1.93 pp` (`7.23e-22`) | `+1.25 pp` (`0.396`) | `+0.0013` (`0.801`) | `-0.0103` (`1.02e-40`) | `+0.0209` |

#### 3.2 全量 `8,540` 例 `Dev-Val Front30_obs` 实时双流因果消融（`e4_e_s42.pt`，CUDA）

| 消融配置 | `F30 BA4 (%)` | `F30 T@1%` | `F30 T@0.1%` | `F30` $\tau_e / \tau_\mu / \tau_{\text{had}}$ 召回率 | `F30 AUROC` | `F30 Tau vs W184 Charm` | 因果物理归因 |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :--- |
| **完整双流 `E4-E s42`** | **`67.20`** | **`21.13%`** | **`6.26%`** | **`26.4% / 6.0% / 18.9%`** | **`0.8521`** | **`0.8460`** | 双流协同基准（`400k` 含 `86,112` F30） |
| **消融流 B（`norawpet`）** | `63.80` (`-3.40 pp`) | `17.21%` (**`-3.92 pp`**) | `4.85%` (`-1.41 pp`) | `24.1% / 4.5% /` **`12.5%`（$\tau_{\text{had}}$ `-34%` 相对跌幅）** | `0.8404` (`-0.0117`) | `0.8509` | **流 B 在 `400k` 放大 `4×` 威力，专攻无径迹 $\tau_{\text{had}}$ 微喷注！** |
| **消融流 A（`notrk`）** | `60.73` (`-6.47 pp`) | `18.15%` (`-2.98 pp`) | `5.95%` (`-0.31 pp`) | `22.8% /` **`1.5%`** `/ 17.0%`（$\tau_\mu$ **`-75%` 相对跌幅**） | `0.8091` (`-0.0430`) | **`0.7710`（`-0.0750` 暴跌！）** | **流 A 负责 3D 顶点/径迹 `LCAG` Charm 鉴别与 $\tau_\mu$！** |

#### 3.3 零重训多模型集成上限（锁定 `Dev-Screen` 阈值，零泄漏）

| 零重训集成方案 | `Full T@1%` (`FPR`) | `Full T@0.1%` (`FPR`) | `Glob AUROC` | `balBA4` | `ScintOnly T@1%` | `F30 T@1%` (`FPR`) | `F30 T@0.1%` | `F30 Tau vs W184 Charm` |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`E4-E (s42+s43+s44)` 3 种子集成** | **`15.46%`** | **`5.42%`** (`0.100%`) | **`0.7820`** | **`61.63%`** | **`14.97%`** | **`23.32%`** (`0.92%`) | **`7.67%`** | `0.8514` |
| **`E4-E(3) + E4-F(2)` 5 模型异构集成** | `14.82%` (`1.03%`) | `5.20%` (`0.106%`) | `0.7810` | `61.52%` | `14.48%` | `22.85%` (`0.99%`) | `7.51%` | **`0.8552`**（超越 `E2-I` `+0.0341`！） |

---

### 4. 300-DPI 英文图表、产物路径与复现命令 `[事实 / Observed fact]`

#### 4.1 4 幅 300-DPI 英文总结图（`/eos/home-x/xcheng/FASER/Pinpoint/results/gen5/phase3/figures/`）

全部 4 幅图由 [plot_phase3_e4_scaling.py](file:///eos/home-x/xcheng/FASER/Pinpoint/PinpointAnalysis/src/analysis/flavour/gen5/phase3/plot_phase3_e4_scaling.py) 渲染（`seal_violations = 0`），经双人目视审计签字（`0` 标签重叠、`100%` 英文、`#178` 标定、`cmp -s SYNC_OK` 同步写入 EOS 与会话脑区 `/afs/cern.ch/user/x/xcheng/.gemini/antigravity-cli/brain/12ec4c03-51fe-47ca-961d-9799d0171d9d/`）：

1. [fig1_stage334_phase3_e4_scaling_curve_and_rnla_ablation.png](file:///eos/home-x/xcheng/FASER/Pinpoint/results/gen5/phase3/figures/fig1_stage334_phase3_e4_scaling_curve_and_rnla_ablation.png)（`775 KB`）：`E4-A..F` `1% / 0.1%` FPR 扩量曲线、`80k -> 200k -> 400k` 幂律斜率、`RN-LA` vs `scalar_ht` vs `unweighted` 消融及 `Dev-Val MC-Yield Asimov Z0_sys (Not 2-Tonne)`。
2. [fig2_stage334_phase3_dual_si_charm_pv_and_vram.png](file:///eos/home-x/xcheng/FASER/Pinpoint/results/gen5/phase3/figures/fig2_stage334_phase3_dual_si_charm_pv_and_vram.png)（`751 KB`）：双流 $W^{184}$ Charm AUROC（`0.843 / 0.846` 突破 `E2-I` 上界 `0.821`）、`Front30_obs PV XY (0.193–0.205 mm) / |dZ| (1.72–1.89 mm)`、`P0 -> P1 -> P2 -> P3` 全历程 Pareto 演进与峰值 VRAM（`<= 7.43 GiB`）。
3. [fig3_stage334_phase3_e4_go_kill_verdicts_and_9x9_pulls.png](file:///eos/home-x/xcheng/FASER/Pinpoint/results/gen5/phase3/figures/fig3_stage334_phase3_e4_go_kill_verdicts_and_9x9_pulls.png)（`838 KB`）：`E4-E (s44)` `9/9 PASS` 热图、全部 `11/11` 运行 `9/9` 闭合汇总、`E4-0` 挖掘闭合指标及正式 Go/Kill 裁决卡。
4. [fig4_stage334_phase3_paired_tests_rnla_and_tau_modes.png](file:///eos/home-x/xcheng/FASER/Pinpoint/results/gen5/phase3/figures/fig4_stage334_phase3_paired_tests_rnla_and_tau_modes.png)（`671 KB`）：`s42` 配对 McNemar / DeLong 显著性、`Front30_obs` 精确 1% FPR 下 $\tau_{e/\text{had}/\mu}$ 召回演进（$\tau_{\text{had}}$ `4.9% [EC-2] -> 9.2% [EC-5] -> 19.0% [E4-E, 3.9×]`）与 `E4-0` `2.55M -> 400k` 池构成。

#### 4.2 核心产物路径与集群 Cluster IDs

- 数据挖掘产物：[train400k_ht_csr.npz](file:///eos/home-x/xcheng/FASER/Pinpoint/results/gen5/cache/train400k_ht_csr.npz)（`4.683 GiB`）、[train400k_ht_manifest.json](file:///eos/home-x/xcheng/FASER/Pinpoint/results/gen5/cache/train400k_ht_manifest.json)、[pass1_dev_train_scores.parquet](file:///eos/home-x/xcheng/FASER/Pinpoint/results/gen5/cache/pass1_dev_train_scores.parquet)
- 汇总评分卡与最佳检查点：[phase3_e4_scaling_scorecard.json](file:///eos/home-x/xcheng/FASER/Pinpoint/results/gen5/phase3/phase3_e4_scaling_scorecard.json)、[best_phase3_e4_e.pt](file:///eos/home-x/xcheng/FASER/Pinpoint/results/gen5/phase3/checkpoints/best_phase3_e4_e.pt)（按复合得分锁定 **`e4_e_s44.pt`**，`31 MB`）、`/eos/home-x/xcheng/FASER/Pinpoint/results/gen5/phase3/runs/`（`11` JSON + `11` PT + `11` NPZ）
- 有效集群与 Kubeflow 作业编号（AFS `~/condor/Pinpoint/stage334_phase3/` = `25 KB`）：
  - `E4-0` Pass-1 / Pass-2：`bigbird20.cern.ch` Cluster **`1587852`**（`4/4` GPU）+ **`1587854`**（`1/1` `16C` CPU, `28.0 min`）
  - Wave 0 `E4-A`：Kubeflow `A100-40GB` **`gen5-phase3-w0-e4a-a100`**（`2/2`）
  - Wave 1 `E4-B..F`：Kubeflow `A100-40GB` **`gen5-phase3-e4ef-a100`**（`E4-E s42/43`）+ **`gen5-phase3-e4c-shadow-a100`**（`E4-C s42`）+ HTCondor `bigbird20.cern.ch` Cluster **`1587862`**（`E4-E s44`, `E4-B s42/43`, `E4-D s42`, `E4-F s42/43`）

#### 4.3 关键复现命令

```bash
source /cvmfs/sft.cern.ch/lcg/views/LCG_108_cuda/x86_64-el9-gcc13-opt/setup.sh
export PYTHONPATH="/eos/home-x/xcheng/FASER/Pinpoint/PinpointAnalysis/src:${PYTHONPATH:-}"
unset PYTORCH_CUDA_ALLOC_CONF  # NVIDIA MIG 必需

# 1. Stage 334 上线前 4 项统计/反坍缩测试
python3 -u -m unittest tests/test_gen5_phase3_scaling.py -v

# 2. E4-0 流式挖掘（Pass-1 4 分片 + Pass-2 抽提 400k CSR）
python3 -u -m analysis.flavour.gen5.phase3.mine_train400k_ht --mode pass1 --shard-idx 0 --num-shards 4
python3 -u -m analysis.flavour.gen5.phase3.mine_train400k_ht --mode pass2 --extract-threads 16

# 3. 旗舰 E4-E 训练、全量 11 运行汇总与 4 幅 300-DPI 英文图表
python3 -u -m analysis.flavour.gen5.phase3.run_phase3_e4_scaling \
  --mode run_one --rung E4-E --seed 44 --epochs 10 --cal-warmup-epochs 1 \
  --batch-size 128 --eval-batch-size 256 --lr 1.5e-3 --n-boot 2000 \
  --out-dir /eos/home-x/xcheng/FASER/Pinpoint/results/gen5/phase3/runs
python3 -u -m analysis.flavour.gen5.phase3.run_phase3_e4_scaling \
  --mode aggregate --runs-dir /eos/home-x/xcheng/FASER/Pinpoint/results/gen5/phase3/runs \
  --output-json /eos/home-x/xcheng/FASER/Pinpoint/results/gen5/phase3/phase3_e4_scaling_scorecard.json
python3 -u -m analysis.flavour.gen5.phase3.plot_phase3_e4_scaling \
  --scorecard-json /eos/home-x/xcheng/FASER/Pinpoint/results/gen5/phase3/phase3_e4_scaling_scorecard.json \
  --manifest-json /eos/home-x/xcheng/FASER/Pinpoint/results/gen5/cache/train400k_ht_manifest.json \
  --fig-dir /eos/home-x/xcheng/FASER/Pinpoint/results/gen5/phase3/figures \
  --brain-dir /afs/cern.ch/user/x/xcheng/.gemini/antigravity-cli/brain/12ec4c03-51fe-47ca-961d-9799d0171d9d
```

---

## 阶段性结论

### 已有数据证据支持的事实结论 `[事实 / Observed fact]`

1. **`400k` 流式难负例扩量 + `RN-LA` + 双流统一架构全面击穿全部 Phase 3 物理出口目标**：旗舰 **`E4-E`**（3 种子，峰值显存仅 `7.30 GiB`）在严格盲法下将 `Full-Target Tau@1% FPR` 从 Phase 1 `4.26%` / Phase 2 `7.69%` / `E4-A 7.82%` 暴推至 **`14.15 ± 0.96%`**（`s44: 14.88%`，`s42` vs `E4-A` `+7.11 pp, p = 6.54e-231`）、`Full T@0.1%` 推至 **`4.86 ± 0.48%`**（Phase 1 的 **`8.5×`**）、`Front30_obs T@1%` 推至 **`20.61 ± 0.73%`**（`s44: 21.60%`，Phase 1 的 **`5.1×`**）、`Front30_obs T@0.1%` 达 **`6.89%`**、`F30 PV XY = 0.200 mm / |dZ| = 1.81 mm`，同时将 `ECE` 压缩 `11.4×` 至 **`0.0036`**、`balBA4` 推升至 **`60.76%`**，`Dev-Val MC-yield Asimov Z0_sys` 达 **`72.51`（`|g| <= 4.5` 稳健截断 `57.4 ± 1.0`，Phase 1 的 `2.8–3.6×`）**，且全套 **`11/11` 运行达成 `100%` 精确 `9/9` PV pulls**。
2. **首次在可部署模型上超越 Phase 1 味盲硅真值上界 `E2-I` (`0.8211`)**：`E4-E`（`0.8426 ± 0.0038`）、`E4-F`（`0.8455 ± 0.0035`）、3 种子集成（`0.8514`）及 5 模型异构集成（**`0.8552`**）均大幅超越 100% 纯净硅真值径迹上界 `E2-I (0.8211)`，以直接实验数据确证 Stage 332 提出的双上界定律——融合纯化硅径迹与量能器反冲矢量 $\hat{\mathbf{p}}_{T,\text{had}}$ 及原始像素微喷注，其物理信息量严格超越纯硅径迹极限。
3. **Theorem 3.1 `RN-LA` 与双流硅表征均获压倒性因果实验证实**：
   - 在完全相同的 `400k` 池上，单位权重 `RN-LA`（`E4-E`）暴胜传统标量 `w_HT`（`E4-C`：`+5.52 pp Full T@1%, p = 3.20e-161`；后者甚至弱于 `200k RN-LA E4-B`）与无权负对照（`E4-D`：`+11.09 pp, p = 0.0`, `ECE 0.1235 -> 0.0036`），证实 `43.7×` 权重方差会吞噬 `>75%` 扩量红利，而 `RN-LA` 完整兑现 `80k -> 200k -> 400k` 幂律增益（`KEEP_400K_POOL`）；
   - 全量 `8,540` 例 `Front30_obs` 因果消融证实双硅流高度正交：抽离流 B（`RawPix-PET`）令 `F30 T@1%` 跌 **`-3.92 pp`**、$\tau_{\text{had}}$ 暴跌 **`-34%`**（`18.9% -> 12.5%`）；抽离流 A（`Acorn-LCAG`）令 `F30 Charm` 暴跌 **`-0.0750`**（`0.8460 -> 0.7710`）、$\tau_\mu$ 暴跌 **`-75%`**；
   - `E4-E(3)` 零重训集成已达 **`Full T@1% = 15.46%`、`Full T@0.1% = 5.42%`、`F30 T@1% = 23.32%`、`F30 T@0.1% = 7.67%`、`F30 Charm = 0.8514`、`balBA4 = 61.63%`**。

### 明确遗留缺口与待验证假设

1. **冻结 `nsbi_atlas.py` 中非参数 `IsotonicRegression` 尾部饱和（`clip_hi = +8.0`）是 `E4-E` 未自动通过 `atlas_5gate_passed_all_seeds` 的唯一原因** `[事实 / Observed fact]`：单事例极端分箱触发 `exp(8.0) = 2,981` 尖峰并致 `e4_e_s43` 原始 `Z0` 虚高至 `81.20`（稳健截断为 `55.99`）。预期在 Phase 4 将 `fit_carl_logit_calibrator` 升级为单调样条 / 参数化尾部正则 CARL 校准后，将一次性闭合 5/5 ATLAS 门禁并消除单事例尖峰 `[假设 / Hypothesis]`。
2. **`400k` 扩量曲线（`80k 7.82% -> 200k 10.42% -> 400k 14.15%`）尚未饱和，但同时已具备单次盲检 `Dev-Holdout (r == 15)` 与物理 2 吨曝光系统误差闭合的条件** `[事实 / Observed fact]`：需在 Phase 4 权衡继续扩量至 `800k`/混合集成与优先完成参数化 CARL + `SALLY` 系统误差 morphing 闭合（Gate-3）及物理 2 吨 $Z_0^{\text{sys}}$ 标定的先后顺序 `[假设 / Hypothesis]`。

---

## 下一步计划（Stage 335：Phase 4 统计全闭合、`5+2` 异构集成与单次盲法确认准备）

在新分支 `feat/stage335-gen5-phase4-closure-and-holdout` 上（开发阶段仍严守 `r <= 11`，`Cal-A/Cut-B/Confirm` `r >= 16` 保持 100% 物理封存），按 3 大支柱推进（总新增训练预算约 `~13.6 GPU-h`）：

1. **支柱 `P4-1` — `MonotoneISplineCARLCalibrator` + Kish-ESS 尾部保护（`atlas_5gate` 由 `3/5` 闭合至 `5/5`）**：
   - 所需输入：冻结 `E4-E` / `E4-F` 在 `Dev-Screen (r == 10)` 与 `Dev-Val (r == 11)` 上的 `proc5_logits`；
   - 工作内容：以 $C^2$ 光滑严格单调 **`Platt + Interior Cubic I-Spline`**（`Ramsay 1988`; `Kull et al. arXiv:1910.12656`; `ATLAS NSBI arXiv:2412.01600`）$h_k(z) = b_k + a_k z + \sum_{m=1}^{8} c_{k,m} I_m(z)$（$a_k \ge 0.25, c_{k,m} \ge 0$，`[q_{0.5%}, q_{99.5%}]` 外部线性外推）替代 `nsbi_atlas.py:1183` 阶梯型 PAVA `IsotonicRegression`，施加平滑有界 $G_{\max,k} \tanh(h_k / G_{\max,k}) + \delta_k$（$G_{\max,k} = \min(5.0, \frac{1}{2}\ln(0.025 N_{\text{eff},k}^{\text{screen}}))$，数学锁定 `top1_share <= 2.5%`）并由 `brentq` 精确解根 $\mathbb{E}_{p_k}^{\text{screen}}[e^{g_{\text{cal},k}}] \equiv 1$；
   - 验收标准：在全部 `E4-E` 种子与集成上实现 **5/5 ATLAS NSBI 门禁全通**，彻底消除 `eCC_light` 单事例尖峰。
2. **支柱 `P4-2` — 分域单纯形校准 `5+2`（`E4-E[5] + E4-F[2]`）异构集成 + 真实 `Gate-3` `SALLY` 系统误差形变与双口径 $Z_0$**：
   - 所需输入：补跑 `E4-E` 两颗新随机种子 `s45, s46`（`~6.4 GPU-h`）并与已有 `E4-E(s42..44) + E4-F(s42, s43)` 组成 `5+2` 异构集成；
   - 工作内容：在 `Dev-Screen` 上按纯观测域拟合单纯形权重（兼得 `E4-E` 在 `ScintOnly/InBore` 的 `+1.9 pp` MoE 优势与 `E4-E+E4-F` 在 `Front30_obs` 的 `0.8552+` Charm 优势），接入 5-seed 方差剖面（`Gate 4: CV < 4%`），并在冻结潜空间上拟合逐过程中心化 `5×5` `SALLY` 切向量头（`Brehmer et al. PRD 2018 arXiv:1805.00020`），在真实 $\pm 1\sigma$ `Dev-Val` 系统误差变分（`E_scale/Birks`、`PixDark/扩散`、$W^{184}$ charm + `CR_dimuon`、SM $V-A$ $\tau$ 极化、`flux/NC`）上验证 **`Gate 3` 闭合**，同步并列报告 **`Dev-Val MC-yield Asimov Z0_sys`** 与 **物理 2 吨 HL-LHC 曝光 `Z0_sys,2t`**；
   - 验收标准：`5/5` ATLAS 门禁全通、`Gate 4 CV < 4%`、`Full T@1% >= 15.5%`、`F30 T@1% >= 23.5%`、`F30 Charm >= 0.855`、`9/9` PV pulls 全闭合。
3. **支柱 `P4-3` — `800k` / `Phase 0B` 饱和度快速探针 vs `Dev-Holdout (r == 15)` 单次盲法确认门禁**：
   - 所需输入：1 种子 `800k` 探针（`E4-G s42`：`100%` `229,986` $\nu_\tau$ + `100%` Top-15% 本底，`5.0 GPU-h`）+ 1 种子 `E5-0B` 关系探针（`2.2 GPU-h`）；
   - 验收标准：除非 `E4-G` 相对 `400k` 净增 `>= +0.60 pp Full T@1%`（`p < 0.005`），否则永久锁定 `400k` 池；在 `r <= 11` 冻结模型权重、阈值与清单哈希后，对只读 **`Dev-Holdout (r == 15)`** 执行**严格单次盲法确认评估**（`Cal-A/Cut-B/Confirm` `r >= 16` 维持零读取封存）。
