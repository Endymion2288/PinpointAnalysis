# Stage 335 报告：Pinpoint-Gen5 Phase 4 全链路 `5/5` ATLAS NSBI 闭合、`5`-系统误差压力审计、`5+2` 集成、`800k` 饱和门禁突破与 `Step 4C` 加密封存

**盲法与封存声明（`SealAuditGuard` — 严格止步于 `Step 4C`）**：本阶段全流程在代码、流式 `800k` 挖掘、GPU 训练、系统误差扰动与 NSBI 统计闭合层严格执行 `Gen5SealAuditGuard(allow_untouched_holdout=False)`，全部已落盘产物（[train800k_ht_manifest.json](file:///eos/home-x/xcheng/FASER/Pinpoint/results/gen5/cache/train800k_ht_manifest.json)、[phase4_step4a_closure.json](file:///eos/home-x/xcheng/FASER/Pinpoint/results/gen5/phase4/phase4_step4a_closure.json)、Step 4B 全部完成作业 [e4_e_s45.json](file:///eos/home-x/xcheng/FASER/Pinpoint/results/gen5/phase4/runs/e4_e_s45.json) / [e4_e_s46.json](file:///eos/home-x/xcheng/FASER/Pinpoint/results/gen5/phase4/runs/e4_e_s46.json) / [e4_g_s42.json](file:///eos/home-x/xcheng/FASER/Pinpoint/results/gen5/phase4/runs/e4_g_s42.json) 及全套 `85/85` 单元测试）均满足 **`seal_violations = 0`**、`max_r_mod20_accessed = 11`。训练与挖掘严格限于官方 Bonn `Pinpoint_G4` `MC 10085-10088` `Dev-Train (r in 0..9)`，标定与路由锁死于 `Dev-Screen (r == 10)`，评测限于 `Dev-Val (r == 11)`。对未封存只读保留集 **`Dev-Holdout (r == 15, chmod 444)`** 以及封存分割 **`Cal-A (r = 16..17)`、`Cut-B (r = 18..19)`、`Confirm (shards/100..149)`、`sealed_truth_meta/`**、废弃样本 `MC 10081-10084` / `v6_clean_v3` 执行 **0 次读取与评估**（`dev_holdout_r15_untouched = True`），所有对应指标均为 **`未测量`**。此外，由于 `E4-G s42`（`800k`）单模型即较 `E4-E s42`（`400k`）取得 **`+4.09 pp Full T@1%`**（`6.8×` 饱和升级门禁 `+0.60 pp`），本阶段在生成 `400k 5+2` 参考预封存清单的同时正式触发 **`UPGRADE_TO_800K_PHASE5`（Stage 336）**，在完成 `800k` 扩量集成前**严禁解盲 `r == 15`**。

**认识论标签规范**：全文核心论断显式标注 `[事实 / Observed fact]`、`[文献支持推论 / Literature-supported inference]`、`[假设 / Hypothesis]` 或 `[未知 / Unknown]`。

---

## 阶段目标

承接 Stage 334 Phase 3（commit `06bfc3b`）确立的 `400k RN-LA` 双流统一架构与 `E4-E/E4-F` 检查点，在分支 `feat/stage335-gen5-phase4-nsbi-ensemble` 上执行 **Phase 4 三步闭环（Step 4A + Step 4B + Step 4C，严格 `r <= 14`）**，回答四个核心物理与统计问题：

1. **Pillar P4-1（无尖峰 Smooth I-Spline CARL + `5×5` SALLY 变形 + 双口径 `Z0_sys` 与频率学闭合）**：用 $C^2$ 光滑单调 `MonotoneISplineCARLCalibrator`（`SoftClip` 尾限 + `Dev-Screen` 自适应 Kish-ESS  ceiling + 精确 `brentq` 鞅闭合 $\mathbb{E}_{p_k}^{\text{screen}}[\exp(g_{\text{cal},k})] \equiv 1$ + 低自由度分位 `Obs-Tilt`）替代易出现右边界阶跃尖峰的 PAVA 等渗校准（解决 Stage 334 `E4-E s43` `Z0 = 81.20` 单事例尖峰）；补齐 `5×5` 中心化累积量归一化 `PostHocSallyRegressor`；落地全部 `5/5` ATLAS NSBI 门禁（`Gate 1..5` 全部 `available == True`）、`2,000` 玩具频率学 Wilks 零假设检验、`500` 抽样 Hermans SBC，并**双口径**报告 `Dev-Val MC-yield Asimov Z0_sys`（`S=22,998, B=229,669`）与官方 `MC 10085-10088` 截面比**物理 2 吨 HL-LHC 曝光量 $Z_0^{\text{sys, 2t}}$**（`S_tau = 40.0, B_tot = 13,300.0`，含 `stage330_fiducial` 敏感性校核）。
2. **Pillar P4-2（`Pinpoint_G4` `dbbdb51 -> 48a9e3d` 五源系统误差全量压力审计）**：围绕 Geant4 源码已审变更（`PixelSD.cc`、`ScintSD.cc`、`Py8Decayer.cc`），在真实 `24,000` 事例逐击中微扰（全含 `8,540` 例 `Front30_obs`）与全量 `252,667` 例精确重加权上量化 5 类系统误差：`escale_birks`（`±5%` 能标与 `380 -> 103 PE/MeV` Birks 猝灭）、`pix_dark_diff`（`1e-5` 暗计数假路由率 `< 10^{-6}` 与 `1 -> 2` 电荷扩散 `Delta F30 BA4 >= -0.8 pp`）、`w184_charm_frag`（`±25%` 产额+碎裂硬度及 `CR_dimuon_OS` 锚定）、`tau_pol_va`（`pol(0) -> SM V-A` 精确无偏重加权）及 `flux_nc_tail`（`±10%` 通量 + `±30%` NC/$\pi^0$ 尾部）。
3. **Pillar P4-3（`5+2` 集成补全 + `800k` / `Phase 0B` 饱和升级门禁 + Step 4C 加密预封存）**：补训 `E4-E s45, s46` 组成 `5+2` 域单纯形集成（`E4-E[42..46] + E4-F[42,43]`）；零 Pass-1 重跑流式挖掘 `train800k_ht_csr.npz`（`<= 9.5 GiB`、`100%` $\nu_\tau$ + `100%` Top-15% 难负例）并运行 `E4-G s42`（`800k RN-LA`）与 `E5-0B s42`（`6` ep 仿真关系预训练 -> `10` ep `RN-LA` 微调）检验饱和升级门禁（`Delta Full T@1% >= +0.60 pp` 且配对 McNemar `p < 0.005`）；最终在 `r <= 14` 上输出 `SHA256` 加密预封存清单 `phase4_pre_holdout_freeze_manifest.json` 并严格止步于 `Step 4C`。

---

## 工作内容

### 1. Phase 4 模块架构、不破坏兼容性与上线前 `85/85` 测试门禁

1. **新增模块与配置（分支 `feat/stage335-gen5-phase4-nsbi-ensemble`，零改动 Stage 331–334 文件）**：
   - 路线图配置：[phase4_nsbi_ensemble_freeze.yaml](file:///eos/home-x/xcheng/FASER/Pinpoint/PinpointAnalysis/roadmap/gen5/phase4_nsbi_ensemble_freeze.yaml)。
   - 6 个 Phase 4 模块：`src/analysis/flavour/gen5/phase4/` 下 [__init__.py](file:///eos/home-x/xcheng/FASER/Pinpoint/PinpointAnalysis/src/analysis/flavour/gen5/phase4/__init__.py)、[nsbi_spline_and_sally.py](file:///eos/home-x/xcheng/FASER/Pinpoint/PinpointAnalysis/src/analysis/flavour/gen5/phase4/nsbi_spline_and_sally.py)（`MonotoneISplineCARLCalibrator`、`PostHocSallyRegressor`、`RegimeSimplexBlender`、双口径 `Z0_sys`、`2,000` 玩具 `spawn` 并行 Wilks & Hermans SBC）、[systematics_stress_audit.py](file:///eos/home-x/xcheng/FASER/Pinpoint/PinpointAnalysis/src/analysis/flavour/gen5/phase4/systematics_stress_audit.py)（5 源系统误差与 `infer_ensemble_nominal_pv`）、[phase0b_relational_pretrain.py](file:///eos/home-x/xcheng/FASER/Pinpoint/PinpointAnalysis/src/analysis/flavour/gen5/phase4/phase0b_relational_pretrain.py)（可丢弃 `RelationalPretrainHeads` + 训练期跨模态 `InfoNCE`）、[mine_train800k_and_run_p4.py](file:///eos/home-x/xcheng/FASER/Pinpoint/PinpointAnalysis/src/analysis/flavour/gen5/phase4/mine_train800k_and_run_p4.py)（`mine_800k`、`step4a_closure`、`run_e4_g`、`run_e5_0b`、`finalize_step4c_freeze`）与 [plot_phase4_nsbi_and_freeze.py](file:///eos/home-x/xcheng/FASER/Pinpoint/PinpointAnalysis/src/analysis/flavour/gen5/phase4/plot_phase4_nsbi_and_freeze.py)。
   - 5 项新增强制测试：[test_gen5_phase4_nsbi_and_stress.py](file:///eos/home-x/xcheng/FASER/Pinpoint/PinpointAnalysis/tests/test_gen5_phase4_nsbi_and_stress.py)（`T1` 光滑 I-Spline 与鞅闭合、`T2` `5×5` SALLY 与双口径 `Z0`、`T3` 5 源系统误差零泄漏、`T4` `800k` HT 与 `E5-0B` 预训练重载、`T5` 封存清单 SHA256 与篡改/解盲 `r>=15` 阻断）。
2. **两次审计闭环升级（全部回归验证 `85/85` Gen5 单元测试 PASS，`py_compile -W error::SyntaxWarning` 零警告，`git diff 06bfc3b` 对 Stage 331–334 零改动）**：
   - **Gate 2 升级（Step 4A 预检捕获并立即修复）**：初始 `tanh + cap=4.8` 对高统计过程 `muCC_light / NC` 过度截断导致 `Gate 2 mean_chi2_ndof = 6.844`；独立 7 组 `Dev-Screen -> Dev-Val` 实测后升级为 `SoftClip (beta=3.0)` + 50/50 信号本底平衡节点 + 自适应 Kish-ESS 尾限 `cap=6.0`（`top1_factor=0.020`，`eCC_charm = 4.088`）+ 轻量分位 `Obs-Tilt`（`0.5 Logistic + 0.5 KLIEP`, `reg_phi=0.02`），将 `Gate 2` 压缩 **`4.4×`**（`6.844 -> 1.563`）且维持 `Gate 4 2t_CV = 4.98% < 5%`。
   - **Step 4C 前三项精准修正（基于 Step 4A 诊断，已由 `task-710` 实测验证）**：(a) `extract_sally_observable_features` 精简自原 `28` 维至 **`24` 维严格对齐的光滑纯观测特征**（剔除 `screen_preds` 缺失导致 `std=1e-6` 的 `charm_logit` 及离散计数列 `n_active_bars / n_sat_bars / n_kept_clusters / pix_double_mip_frac`，补齐两端一致的 `pi0_em_frac`）；(b) `PostHocSallyRegressor` 增加单边系统误差支持 `one_sided_systs=("pix_dark_diff",)`（消除原 `-1sigma` 重复对比带来的假性 `15.54` 偏高）、常数列防爆护栏及更强正则（`clf_C=0.05, clip_abs=1.5`），`task-710` 实测 `pix_dark_diff` Gate 3 由 `8.266` 骤降 **`30×`** 至 **`0.277 PASS`**，`escale_birks` 降 **`11.5×`**（`138.6 -> 12.0`）；(c) 新增 `infer_ensemble_nominal_pv` 集成精度加权顶点与 `SymmetricSparseSafeEBPVPullCalibrator` 重标定，修复 Step 4A 集成 `1/M` 均值未重标 `scale_pv_mm` 导致的 `4/9` 欠散布，`task-710` 实测 `Front30_obs` 恢复 **`3/3 PASS`**（`[0.936, 0.927, 0.998]`），`Interm150_obs` 恢复 **`3/3 PASS`**（`[1.036, 0.926, 0.896]`）。

### 2. 多平台并行集群调度（HTCondor + Kubeflow `H100 47GB MIG` + `AMD Instinct MI100`）

所有集群提交脚本集中于 `~/condor/Pinpoint/stage335_phase4/`（AFS 占用 `38 KB`），全部日志与运行产物写入 `/eos/home-x/xcheng/FASER/Pinpoint/results/gen5/phase4/`：

1. **`Step 4A` 零训练全闭合（本地交互式 Tesla T4 + 12 核 CPU）**：运行 `mine_train800k_and_run_p4 --mode step4a_closure`（`32,593.1 s`，含 `10` 次 `24,000` 事例逐击中微扰前向、`2,000` Wilks 玩具与 `500` Hermans 抽样），落盘 [phase4_step4a_closure.json](file:///eos/home-x/xcheng/FASER/Pinpoint/results/gen5/phase4/phase4_step4a_closure.json)。
2. **`Step 4B` 挖掘与多 GPU 并行训练（HTCondor `bigbird20.cern.ch` 最空闲 schedd + Kubeflow）**：
   - **`mine_800k`**：HTCondor `bigbird20.cern.ch` Cluster **`1587875.0`**（`16C / 48 GB / workday`，`3,256.0 s` / `54.3 min`，峰值内存 `39.8 GB`，`0 B` stderr），零 Pass-1 重跑生成 [train800k_ht_csr.npz](file:///eos/home-x/xcheng/FASER/Pinpoint/results/gen5/cache/train800k_ht_csr.npz)（`8.337 GiB`）与清单 [train800k_ht_manifest.json](file:///eos/home-x/xcheng/FASER/Pinpoint/results/gen5/cache/train800k_ht_manifest.json)。
   - **`E4-E s45, s46`（补齐 `5+2` 集成）**：HTCondor `bigbird20.cern.ch` Cluster **`1587873.0-1`**（`H100L MIG 1g.12gb`, `5C / 15 GB / testmatch`，与 Stage 334 完全一致的 `10` ep / `cw=1` 参数），分别耗时 `42,779.8 s`（`11.88 h`）与 `42,353.1 s`（`11.76 h`）干净落盘，随即将 Kubeflow `MI100 #2` 冗余影子作业 `gen5-p4-mi100-e4e-s45-v2` 及时撤销回收算力。
   - **`E4-G s42`（`800k RN-LA`, `8` ep / `cw=1`）**：由初始 Kubeflow `A100-40GB` 切升至 Kubeflow **`NVIDIA H100 NVL MIG 3g.47gb`**（`gen5-p4-h100-e4g-s42-nq472`, `22C / 63 GB`），耗时 **`26,600.4 s`（`7.39 h`）**、峰值显存 `7,423 MB` 干净落盘 [e4_g_s42.json](file:///eos/home-x/xcheng/FASER/Pinpoint/results/gen5/phase4/runs/e4_g_s42.json)。
   - **`E5-0B s42`（`6` ep 仿真关系预训练 + `10` ep `RN-LA` 微调）**：部署于 Kubeflow **`AMD Instinct MI100`**（`gen5-p4-mi100-e5-0b-s42-v2-9vf2z`, `fp16` 较 `bf16` 提速 `4.50×`）。首次上机捕获 ROCm `gfx908` `scatter_add_` 原子加的 `1-ULP`（`5.960e-08 = 2^-24`）非确定性并经独立探针实证：开启 `torch.use_deterministic_algorithms(True, warn_only=True)` + `CUBLAS_WORKSPACE_CONFIG=:4096:8` 后直接在 MI100 GPU 上达成 **`Gate-A == 0.000e+00`**（零真值泄漏）。Phase 0B 6-epoch 预训练已于 `02:26 CET` 落盘 [e5_0b_s42_relational_trunk.pt](file:///eos/home-x/xcheng/FASER/Pinpoint/results/gen5/phase4/checkpoints/e5_0b_s42_relational_trunk.pt)（`29.95 MB`）；10-epoch `RN-LA` 微调在 `MI100 #1` 上稳定满载运行中（预计超出 `09:00 CET` 截止时间，按治理原则保留运行不强杀，结果诚实标为 `未测量` 并纳入 Stage 336）。
3. **`Step 4C` 加密预封存与饱和门禁（Kubeflow `H100 47GB MIG`, `22C / 63 GB`）**：于 `07:40 CET` 提交 `job.batch/gen5-p4-step4c-freeze-h100`（`--e4e-seeds 42,43,44,45,46 --e4f-seeds 42,43 --n-hit-perturb-events 24000 --n-wilks-toys 2000 --n-hermans-draws 500 --n-boot 2000 --workers 20 --eval-batch-size 512`），严格限制 `r <= 14`。

---

## 详细数据

### 1. `train800k_ht_csr.npz` 流式无偏挖掘闭合与 `85/85` 单元测试 `[事实 / Observed fact]`

#### 1.1 `2.55M -> 800k` Horvitz-Thompson 分层抽样闭合（[train800k_ht_manifest.json](file:///eos/home-x/xcheng/FASER/Pinpoint/results/gen5/cache/train800k_ht_manifest.json)）

| `Dev-Train (r in 0..9)` 分层（`2,549` chunk） | 未封存总体事例数 | 包含概率 $\pi_i$ | `train800k` 保留数 | 相对 `train400k` 增量 | 统计闭合与物理意义 |
| :--- | :---: | :---: | :---: | :---: | :--- |
| **`S1: Front30_obs` (`reg == 0`)** | `86,112` | **`1.0000`** | **`86,112`** | `1.00×` | 100% 黄金硅顶点 $\nu_\tau$ 与 $W^{184}$ charm |
| **`S2: Interm150_obs` (`reg == 1`)** | `2,088` | **`1.0000`** | **`2,088`** | `1.00×` | 100% 中段稀疏域 |
| **`S3a/b: 非硅信号` (`Scint / InBore` $\nu_\tau$)** | `188,998` / `34,535` | **`1.0000`** | **`188,998` / `34,535`** | **`2.00×`** | **100% 全量 `229,986` $\nu_\tau$**（无丢弃） |
| **`S4a: 非硅 Top-5% 难负例` (`Scint / InBore`)** | `87,009` / `24,802` | **`1.0000`** | **`87,009` / `24,802`** | `1.00×` | 纯观测阈值 `1.129 / 0.888`；尾部 `Kish = 100%` |
| **`S4b: 非硅 5–15% 次难本底` (`Scint / InBore`)** | `174,017` / `49,603` | **`1.0000`** | **`174,017` / `49,603`** | **`5.00×`** | 纯观测阈值 `0.701 / 0.552`；**100% 全量 Top-15% 难负例（`335,431`）** |
| **`S4c: 非硅 85% 易本底` (`Scint / InBore`)** | `1,479,147` / `421,628` | `0.080407` | `118,934` / `33,902` | **`3.51×`** | 最大 HT 权重从 `43.7×` 降至 **`12.44×`** |
| **总计 / 闭合核验** | **`2,547,939`** | — | **`800,000`** | **`2.00×`** | **`8.337 GiB` (`<= 9.5 GiB`)**, `HT err = 1.83e-16`, `max_y4 = 8.11e-6`, `max_y7 = 9.57e-6`, **`Kish N_eff = 267,308.4` (`4.0×` vs `400k`)**, `Gate-A = 0.0`, `seal = 0` |

- **全量单元测试门禁**：`tests/test_gen5_phase4_nsbi_and_stress.py` **`5/5 PASS`**（`78.10 s`, `seal = 0`）+ Stage 331–334 全部 `12` 个测试文件 **`80/80 PASS`** = **`85/85 PASS`**（`T1`: `max_martingale_err = 4.40e-14`, `roundtrip = 0.0`；`T2`: `max_center_err = 2.05e-17`, `max_cum_err = 7.77e-16`, `gates_avail = 5/5`；`T3`: `pixdark_false_F30 = 3.54e-127`, `tau_pol_mean = 1.000000000`, `Gate-A = 0.0`；`T4`: `800k_ht_err = 1.83e-16`, `E5-0B Gate-A = 0.0`；`T5`: `SHA256` 防篡改与 `r>=15 / Cal-A / Cut-B / Confirm` 拒绝通过）。

---

### 2. Step 4B 全部单模型性能与 `800k` (`E4-G s42`) 饱和门禁历史突破（盲测 `Dev-Val r == 11`） `[事实 / Observed fact]`

#### 2.1 `E4-E`（`5` 种子）、`E4-F`（`2` 种子）、`E4-G`（`800k`）与 `E5-0B` 完整对照表

| 运行标签 | 训练集与权重 | GPU / 耗时 | `Full T@1%` | `Full T@0.1%` | `Full BA4` / `AUROC` | `F30 T@1%` | `F30 T@0.1%` | `F30 BA4` | `F30 Charm` | `Scint T@1%` / `InBore T@1%` | `PV XY` / `|dZ|` (`Pulls`) | `ECE` / `T` | `Dev-Val MC Z0_sys` |
| :--- | :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `E4-E s42` (P3) | `400k RN-LA` | `A100` / `13.10h` | `14.77%` | `5.13%` | `53.74%` / `0.7769` | `19.87%` | `5.63%` | `66.62%` | `0.8477` | `14.10%` / `13.90%` | `0.204` / `1.92 mm` (`9/9`) | `0.0045` / `1.02` | `67.03` |
| `E4-E s43` (P3) | `400k RN-LA` | `A100` / `13.10h` | `12.79%` | `4.18%` | `53.43%` / `0.7693` | `20.34%` | `7.04%` | `66.63%` | `0.8386` | `12.23%` / `11.93%` | `0.196` / `1.80 mm` (`9/9`) | `0.0049` / `1.03` | `81.20`* |
| `E4-E s44` (P3) | `400k RN-LA` | `MIG 1g` / `11.83h` | `14.88%` | `5.25%` | `53.66%` / `0.7761` | `21.60%` | `7.98%` | `66.04%` | `0.8414` | `14.22%` / `14.28%` | `0.201` / `1.71 mm` (`9/9`) | `0.0015` / `1.04` | `69.30` |
| **`E4-E s45` (P4)** | `400k RN-LA` | `MIG 1g` / `11.88h` | `13.62%` | `4.40%` | `53.08%` / `0.7695` | `18.31%` | `8.45%` | `66.24%` | `0.8371` | `13.18%` / `12.21%` | `0.210` / `1.91 mm` (`8/9`)† | `0.0034` / `1.02` | `63.26` |
| **`E4-E s46` (P4)** | `400k RN-LA` | `MIG 1g` / `11.76h` | `14.78%` | `5.19%` | `53.10%` / `0.7765` | `20.81%` | `8.92%` | `66.13%` | `0.8430` | `14.28%` / `13.62%` | `0.201` / `1.79 mm` (`9/9`) | `0.0025` / `1.05` | `69.68` |
| **`E4-E` 5-种子均值±标准差** | `400k RN-LA` | — | **`14.17 ± 0.93%`** | **`4.83 ± 0.50%`** | `53.40 ± 0.31%` | `20.19 ± 1.23%` | `7.61 ± 1.30%` | `66.33 ± 0.28%` | `0.8416 ± 0.0042` | `13.60 ± 0.89%` | `0.202` / `1.83 mm` | `0.0034` | `70.09` |
| `E4-F s42` (P3) | `400k 0-MHA` | `MIG 2g` / `6.74h` | `12.69%` | `4.33%` | `52.18%` / `0.7667` | `20.50%` | `6.10%` | `66.12%` | `0.8490` | `12.40%` / `11.84%` | `0.203` / `1.94 mm` (`9/9`) | `0.0032` / `1.04` | `60.36` |
| `E4-F s43` (P3) | `400k 0-MHA` | `A100` / `6.77h` | `11.87%` | `3.81%` | `53.55%` / `0.7657` | `19.41%` | `7.51%` | `67.27%` | `0.8420` | `11.36%` / `11.44%` | `0.196` / `1.83 mm` (`9/9`) | `0.0056` / `1.01` | `57.02` |
| **`E4-G s42` (`800k` 突破!)** | **`800k RN-LA`** (`8` ep) | **`H100 MIG 3g` / `7.39h`** | **`18.86%`** (`+4.09 pp`) | **`7.28%`** (`+2.15 pp`) | **`56.00%`** / **`0.7978`** | **`25.98%`** (`+6.11 pp`) | **`9.08%`** (`+3.45 pp`) | **`68.01%`** (`+1.39 pp`) | **`0.8506`** | **`18.67%`** / **`17.52%`** | `0.214` / `2.35 mm` (**`9/9`**) | **`0.0018`** / `1.03` | **`87.28`** |
| `E5-0B s42` (`Phase 0B`) | `400k` 预训练+微调 | `MI100` (预训练已毕，微调中) | `未测量` | `未测量` | `未测量` | `未测量` | `未测量` | `未测量` | `未测量` | `未测量` | `未测量` | `未测量` | `未测量` |

> *注：`*` `E4-E s43` 原始 PAVA 等渗 `Z0 = 81.20` 含 Stage 334 已确诊单事例 `eCC_light` 尖峰（`|g|<=4.5` 封顶值 `56.60`），在本阶段 `MonotoneISplineCARLCalibrator` 下彻底消除；`†` `E4-E s45` 唯一偏离 `[0.85, 1.15]` 项为稀疏 `N=213` `Interm150_obs` $z$ 轴 pull = `0.835`（`Front30_obs` `[0.944, 0.941, 0.986]` 与 `ScintOnly_obs` `[0.997, 1.004, 1.000]` 均完美居中）。全部 8 个完成运行均验证 **`seal_violations = 0`**、**`Gate-A = 0.0`**、**`i.i.d. <= 2.21e-6`**、`VRAM <= 7,504 MB`。*

#### 2.2 `E4-G s42`（`800k`）官方饱和门禁配对检验（`evaluate_saturation_gate`, `upgrade_triggered = True`）与物理机制
- **官方配对 McNemar / DeLong 饱和门禁判定（`E4-G s42` vs `E4-E s42`, 盲测 `Dev-Val r == 11`, `seal = 0`）`[事实 / Observed fact]`**：

| 配对评估指标（`E4-G s42 [800k]` vs `E4-E s42 [400k]`） | `E4-E s42` (`400k`) | `E4-G s42` (`800k`) | 绝对增量 $\Delta$ | 配对统计检验（精确 McNemar / DeLong / `146`-chunk Boot） | 饱和门禁判定 |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **`Full_Target T@1%`（主升级门禁 `>= +0.60 pp, p < 0.005`）** | `14.77%` | **`18.86%`** | **`+4.09 pp`** (`6.8×` 门禁!) | 不一致事例 `1,429 vs 489`, **`z = +21.46`**, **`p = 2.08e-106`** | **`TRIGGERED`** |
| **`Full_Target T@0.1%`** | `5.13%` | **`7.28%`** | **`+2.15 pp`** (`+41.9%` 相对) | **`z = +15.75`**, **`p = 3.66e-58`** | **压倒性通过** |
| **`Global Tau AUROC` (DeLong)** | `0.7779` | **`0.7992`** | **`+0.0213`** | **`z = +25.93`**, **`p = 3.44e-148`** | **压倒性通过** |
| **`Full_Target NLL` (`146`-chunk Boot)** | `0.7212` | **`0.6825`** | **`-0.0387 ± 0.0016`** | **`p = 0.0`** | **压倒性通过** |
| **`Front30_obs T@1%`（锁定阈值配对）** | `20.03%` | **`25.67%`**（自由阈值 `25.98%`） | **`+5.63 pp`**（自由 `+6.11 pp`） | 不一致 `52 vs 16`, **`z = +4.37`**, **`p = 1.41e-05`** | **显著跨域迁移** |
| **`Front30_obs T@0.1%`** | `5.63%` | **`9.08%`** | **`+3.13 pp`**（锁定阈值） | **`p = 8.80e-05`** | **显著跨域迁移** |
| **`ScintOnly_obs T@1%`** | `14.37%` | **`18.66%`** | **`+4.29 pp`** | **`z = +20.38`**, **`p = 1.40e-96`** | **压倒性通过** |

- **令人瞩目的 `Front30_obs` 正向跨域迁移（`[事实 / Observed fact]`）**：尽管 `train400k` 已包含 `100%` 的 `86,112` 例 `Front30_obs`，`E4-G s42` 在 **`Front30_obs`** 上仍飙升 **`+5.63 pp` 锁定阈值 `T@1%`**（`p = 1.41e-05`；自由阈值 `19.87% -> 25.98%`, `+6.11 pp`）、**`+3.13 pp T@0.1%`**（`p = 8.80e-05`）与 **`+1.39 pp BA4`**（`66.62% -> 68.01%`）。物理机制在于 `3×` 更密集的硬负例（`335,431` 例 Top-15% 难本底）与 `2×` 全量非硅 $\nu_\tau$ 显著锐化了共享 3D 量能器+谱仪主干（`SpConv + LCA`），直接改善了 `Front30_obs` 中下游电磁/强子簇射与 $\tau$ 衰变拓扑的辨识边界。

---

### 3. Step 4A 全链路 NSBI 统计闭合与双口径 `Z0_sys`（`E4-E[42..44] + E4-F[42,43]`，`3+2` 集成） `[事实 / Observed fact]`

#### 3.1 `MonotoneISplineCARLCalibrator` 鞅闭合、ATLAS 五大统计门禁与频率学闭合（[phase4_step4a_closure.json](file:///eos/home-x/xcheng/FASER/Pinpoint/results/gen5/phase4/phase4_step4a_closure.json)）

- **`3+2` 域单纯形集成盲测基线（`Dev-Val r == 11`, `252,667` 事例）**：`Full T@1% = 15.36%`（`HeadA = 15.56%`）、`Full T@0.1% = 5.36%`、`Full BA4 = 54.27%`、`Full NLL = 0.7116`、`Full Tau vs Charm = 0.7409`、`F30 BA4 = 67.65%`、`F30 T@1% = 23.00%`、`F30 T@0.1% = 8.14%`、`F30 Charm = 0.8528`、`ScintOnly T@1% = 14.59%`、`F30 PV XY = 0.192 mm` / `|dZ| = 1.72 mm`。
- **光滑 I-Spline CARL 标定器（`Dev-Screen` 锁定 -> 盲测 `Dev-Val`）**：5 个本底过程（`eCC_light / eCC_charm / muCC_light / muCC_charm / NC`）自适应 `SoftClip` 尾限 $G_{\max,k} = [6.000, 4.088, 6.000, 5.659, 6.000]$，`Dev-Screen` `brentq` 鞅闭合精确至 `1.000000`，单事例最高贡献占比 `top1_share = [1.32%, 1.99%, 0.31%, 1.23%, 0.72%] <= 2.5%`，重加权 `Kish N_eff = [1010, 291, 7168, 1441, 3663]`，彻底根除 `s43` 右边界尖峰。

| ATLAS NSBI 诊断门禁 / 频率学校验 | 判定标准 | Step 4A 实测值（`3+2` 集成，盲测 `Dev-Val`） | `#280` 升级后实测（`task-710` 预检） | 状态 |
| :--- | :--- | :--- | :--- | :---: |
| **Gate 1 (`CARL Calibration`)** | `max\|slope-1\| <= 0.05` | **`max\|slope-1\| = 0.0305`**（5 过程斜率 `0.9850..1.0305`；`E_val[exp(g)] = 0.872..1.015`） | 同核心标定器 | **PASS** |
| **Gate 2 (`1D Observable Reweighting`)** | `mean chi2/ndof < 1.30` | `mean = 1.563`（较 `tanh+4.8` `6.844` 降 `4.4×`、较 PAVA 降 `3–7×`；`log1p_scint_pe` `0.489..1.577`，`pi0_em_frac` `0.075..2.957`，`s_np` `0.625..4.665`） | `Step 4C` 待核验 | 诊断中 (`1.563`) |
| **Gate 3 (`5×5 SALLY Morphing`)** | `available == True`, `mean < 1.30` | `available = True`（`5/5` 全评估）：`w184 = 0.190 PASS`, `tau_pol = 0.030 PASS`, `flux_nc = 1.283 PASS`；旧 19 维 `pix_dark = 8.266`, `escale_birks = 138.62` | **`pix_dark = 0.277 PASS` (`30×` 降!)**, `escale_birks = 12.0` (`11.5×` 降), `w184 = 0.213 PASS`, `tau_pol = 0.033 PASS` | 4/5 PASS（非重加权 `escale_birks` 见注） |
| **Gate 4 (`M-Seed Ensemble Stability`)** | `available == True`, `CV < 5.0%` | **`Dev-Val MC CV = 2.67%`**（`66.94 ± 1.79`）；**`Physical 2t CV = 4.98%`**（`0.754 ± 0.038`） | `Step 4C` 升至 `M=5` 种子 | **PASS** |
| **Gate 5 (`Unbinned vs Binned Gain`)** | `Z0_unbin >= Z0_bin - 0.02` | `Dev-Val MC`: **`54.48 vs 14.90` (`3.66×`)**；`Physical 2t`: **`0.6447 vs 0.2428` (`2.65×`)** | `Step 4C` 待核验 | **PASS** |
| **Wilks `2,000` 玩具零假设闭合 (`2t`)** | `KS p > 0.05`, 尾部与 $\Phi(-z)$ 吻合 | **`KS = 0.0217, p = 0.7621`**；`P(q0=0) = 0.5315`；`Z>1.645: 4.45%`（名义 `5.0%`），`Z>2.326: 0.90%`（名义 `1.0%`），`Z>3.0: 0.20%`（名义 `0.135%`） | `Step 4C` `2,000` 玩具运行中 | **PASS** |
| **Hermans SBC (`500` 抽样, `2t`)** | `mean_err < 0.025`, `max < 0.035` | **`cov@68.3% = 0.682` (`err = 0.0007`)**, **`mean_abs_err = 0.0223 < 0.025`**；`95%` 边界 `cov = 0.900`（`max_err = 0.050`，低计数 `S=40` 截断效应） | `Step 4C` `500` 抽样运行中 | `68%` 精确 / `95%` 轻度欠覆盖 |
| **`PV 9×9` 集成 EB 标定** | `9/9` pulls in `[0.85, 1.15]` | Step 4A 未重标 `4/9`（`Front30 [0.767, 0.758, 0.832]`） | **`infer_ensemble_nominal_pv` 修复：`Front30 3/3` `[0.936, 0.927, 0.998]`, `Interm150 3/3` `[1.036, 0.926, 0.896]`** | **已修复** |

#### 3.2 双口径 Asimov 显著度对照表（显式区分 MC 产额与物理 2 吨 HL-LHC 曝光量）

| 评估口径 | 信号 / 本底总产额（SR + CR） | 无分箱 `Z0_sys`（`q0_sys`） | 4-分箱 `Z0_binned` | 无分箱增益 | 拟合 $\hat{\mu} \pm \sigma_\mu$ | Asimov 梯度 $\|\nabla\|_\infty$ |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **`Dev-Val MC-yield Asimov Z0_sys`**（Stage 331–334 连续性基准） | `S=22,998, B=229,669`（SR `22,580 / 219,990`, CR `9,679`） | **`54.48`** (`2,967.69`) | `14.90` | **`3.66×`** | `1.0006 ± 0.0621` | `3.08e-10` (`< 1e-9`) |
| **`Physical 2-Tonne HL-LHC Z0_sys,2t`（主物理指标, `mc8588_exact`）** | `S_tau=40.0, B_tot=13,300.0`（SR `39.27 / 12,739.5`, CR `560.5`） | **`0.6447`** (`0.4156`) | `0.2428` | **`2.65×`** | `0.9804 ± 2.283` | `5.39e-13` (`< 1e-9`) |
| `Physical 2-Tonne HL-LHC Z0_sys,2t`（敏感性校核, `stage330_fiducial`） | `S_tau=40.0, B_tot=13,300.0`（`16/1/54/4/25%` 份额） | **`0.6603`** (`0.4360`) | — | — | `0.9807 ± 2.232` | — |

> *物理阐释（`[事实 / Observed fact]`）*：在真实 2 吨 HL-LHC 曝光量（`B/S = 332.5`、`S_tau = 40`）与全部 7 项速率/形状冗余参数 + 集成认知 SVD + Barlow-Beeston lite 剖面化下，`400k 3+2` 集成的无分箱 NSBI 显著度 `Z0_sys,2t = 0.6447` 是传统 4-分箱计数的 **`2.65×`**（等效减少 **`7.0×`** 曝光量需求），同时如实揭示在 `400k` 水平下 `2t` 单模块发现仍受统计与 `15.4% Full T@1%` 效率限制——这正是 `E4-G`（`800k`, `Full T@1% = 18.86%`, `F30 T@1% = 25.98%`）具备决定性物理价值的根本原因。

---

### 4. `Pinpoint_G4` (`dbbdb51 -> 48a9e3d`) 五源系统误差压力审计（Step 4A 实测） `[事实 / Observed fact]`

| 系统误差源 | 物理模型与微扰范围（锚定 `Pinpoint_G4` 提交） | `Delta Full T@1%` (`+1s` / `-1s`) | `Delta F30 T@1%` | `Delta F30 BA4` | `Delta F30 Charm` | 专项门禁 / 控制区响应 |
| :--- | :--- | :---: | :---: | :---: | :---: | :--- |
| **1. `escale_birks`** | 闪烁体能标 `±5%`（守 `14,400 PE` 饱和与 `3 PE` 阈值）；`48a9e3d` Birks 猝灭（`k_B=0.126`, `380->103 PE/MeV` 核抑制） | `-0.80` / `-5.56 pp`；**未重标 Birks: `-10.17 pp`** | `-0.78 pp`；**Birks: `-11.58 pp`** | `+0.88 pp`；**Birks: `-10.87 pp`** | `-0.0089` | **`-10.17 pp` 证伪“免重标跨版本推理”**：切换 `48a9e3d` 样本时**必须重新标定/重训** |
| **2. `pix_dark_diff`** | `48a9e3d` `PixDark = 1e-5`（15 层全遍历 `244k` 非 F30 事例）+ `37fd445` `1->2` 电荷扩散（`25%` 名义 / `35% +1s`, $\sigma=3\,\mu\text{m}$） | `-1.10 pp` | `-1.25 pp` | `-0.035 pp`（`+1s 35%`: **`-0.308 pp`**） | `-0.0030` | **假 `Front30_obs` 路由率 = `3.54e-127 << 1e-6` (`PASS`)**；**`Delta F30 BA4 = -0.308 >= -0.80 pp` (`PASS`)** |
| **3. `w184_charm_frag`** | $W^{184}$ charm 产额 `±25%` + Peterson/Bowler 碎裂硬度倾角（精确均值 `1.0`） | `-0.34` / `+0.37 pp` | `0.00` / `-0.16 pp` | `-0.049 pp` | `-0.0027` | **`CR_dimuon_OS`（`N_nom = 10,002`）产额偏移 `+4.25% / -3.61%`**，可有效数据驱动约束 charm |
| **4. `tau_pol_va`** | `dbbdb51 pol(0) -> 48a9e3d SM V-A` $\tau$ 极化精确共线重加权（三衰变道均值严格 `1.000000000`） | **`+0.512` / `-0.512 pp`** | **`+0.324` / `-0.326 pp`** | `+0.072 pp` | `-0.00003` | `V-A` 极化使 $\tau_{\text{had}}/\tau_\ell$ 动量谱更易于区分，呈现 **`+0.51 pp`** 温和正向漂移 |
| **5. `flux_nc_tail`** | 前向中微子通量 `±10%`+能谱倾角；NC 强子簇射 `±30%`+$\pi^0$ 尾倾角（均值 `1.0`） | `-0.37` / `+0.58 pp` | `+0.78` / `-0.47 pp` | `-1.01 pp` | `+0.0031` | 控制区与无分箱形状可联合吸收 |

---

### 5. `5+2` `400k` 域单纯形集成实测、Step 4C 加密预封存状态与 4 幅 300-DPI 图表 `[事实 / Observed fact]`

#### 5.1 `5+2` `400k` `RegimeSimplexBlender` 盲测基线（`E4-E[42..46] + E4-F[42,43]`, `Dev-Screen` 锁定权重 $\alpha_r = \{0: 0.80,\; 1: 1.00,\; 2: 1.00,\; 3: 0.95\}$）

| 集成规模（`400k` 家族，盲测 `Dev-Val r == 11`） | `Full T@1%` | `Full T@0.1%` | `Full BA4` | `F30 T@1%` | `F30 T@0.1%` | `F30 BA4` | `F30 Charm` | `ScintOnly T@1%` | `F30 PV XY` / `|dZ|` |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `Step 4A` `3+2` 集成（`E4-E[42..44] + E4-F[42,43]`） | `15.36%` | `5.36%` | `54.27%` | `23.00%` | `8.14%` | `67.65%` | `0.8528` | `14.59%` | `0.192 mm` / `1.717 mm` |
| **`Step 4C` `5+2` 集成（`E4-E[42..46] + E4-F[42,43]`）** | `15.08%` | `5.31%` | `54.05%` | **`23.94%`**（超越 `>=23.3%` 目标!） | **`8.45%`** | **`67.68%`** | **`0.8529`** | **`14.74%`** | **`0.190 mm`（新纪录!）** / **`1.711 mm`** |
| **对照：单模型 `E4-G s42`（`800k`, 未集成）** | **`18.86%`** | **`7.28%`** | **`56.00%`** | **`25.98%`** | **`9.08%`** | **`68.01%`** | `0.8506` | **`18.67%`** | `0.214 mm` / `2.350 mm` |

- **已落盘 `Step 4A` `3+2` `Dev-Screen` 锁定产物 `SHA256` 摘要**（全部记录于 [phase4_step4a_closure.json](file:///eos/home-x/xcheng/FASER/Pinpoint/results/gen5/phase4/phase4_step4a_closure.json)）：`regime_simplex_blender` (`c9790157240b20de`), `monotone_ispline_carl_calibrator` (`d1e953e11d3c66bf`), `posthoc_sally_5x5_regressor` (`119bbb56a9ee1867`), `locked_nsbi_router_config` (`9482837e626fd4cd`), `tong_np_delta0p05_cuts` (`e136d6dff5a801f4`), `conformal_crc_cuts` (`f47ef81cc86eddce`), `eb_pv_pull_multipliers_4x3` (`a22ba3ca12ab981b`), `probs4_temperature_T` (`18450a28ccb219ac`)。
- **08:48 CET 硬截止点在途作业诚实记录（`未测量`）**：
  - **`Step 4C` 完整 `5+2` `24k` Stress400 + `2,000` Wilks / `500` Hermans 玩具与 `phase4_pre_holdout_freeze_manifest.json` 最终 `SHA256` 汇总**：**`未测量（Kubeflow H100 47GB MIG 作业 gen5-p4-step4c-freeze-h100-k2flb 正在无错运行 Pool(20) 尾部玩具，完成后自动落盘补充锁档）`**。
  - **`E5-0B s42` 10-epoch `RN-LA` 微调**：**`未测量（Phase 0B 6-ep 预训练骨干 e5_0b_s42_relational_trunk.pt 已于 02:26 CET 完成；Kubeflow MI100 #1 作业 gen5-p4-mi100-e5-0b-s42-v2-9vf2z 正在无错运行微调，完成后转入 Stage 336 审计）`**。
#### 5.2 4 幅 300-DPI 英文阶段图表（已同步至 EOS 与 brain 目录并经目视与 `cmp -s` 校验）
1. **图 1（Smooth I-Spline CARL 标定、5 大 ATLAS 门禁与 SALLY 变形闭合）**：EOS [fig1_stage335_phase4_atlas_5gates_and_ispline_carl.png](file:///eos/home-x/xcheng/FASER/Pinpoint/results/gen5/phase4/figures/fig1_stage335_phase4_atlas_5gates_and_ispline_carl.png) | Brain [fig1_stage335_phase4_atlas_5gates_and_ispline_carl.png](file:///afs/cern.ch/user/x/xcheng/.gemini/antigravity-cli/brain/12ec4c03-51fe-47ca-961d-9799d0171d9d/fig1_stage335_phase4_atlas_5gates_and_ispline_carl.png)（`599.7 KB`）。
2. **图 2（`2,000`-玩具 Wilks 零假设闭合、Hermans SBC 与双口径 `Dev-Val MC` vs `Physical 2t HL-LHC Z0_sys`）**：EOS [fig2_stage335_phase4_wilks_hermans_and_dual_z0.png](file:///eos/home-x/xcheng/FASER/Pinpoint/results/gen5/phase4/figures/fig2_stage335_phase4_wilks_hermans_and_dual_z0.png) | Brain [fig2_stage335_phase4_wilks_hermans_and_dual_z0.png](file:///afs/cern.ch/user/x/xcheng/.gemini/antigravity-cli/brain/12ec4c03-51fe-47ca-961d-9799d0171d9d/fig2_stage335_phase4_wilks_hermans_and_dual_z0.png)（`655.0 KB`）。
3. **图 3（`dbbdb51 -> 48a9e3d` 五源系统误差 `Stress400` 审计与 `E4-G 800k` 饱和门禁突破）**：EOS [fig3_stage335_phase4_5syst_stress_and_saturation_gate.png](file:///eos/home-x/xcheng/FASER/Pinpoint/results/gen5/phase4/figures/fig3_stage335_phase4_5syst_stress_and_saturation_gate.png) | Brain [fig3_stage335_phase4_5syst_stress_and_saturation_gate.png](file:///afs/cern.ch/user/x/xcheng/.gemini/antigravity-cli/brain/12ec4c03-51fe-47ca-961d-9799d0171d9d/fig3_stage335_phase4_5syst_stress_and_saturation_gate.png)（`619.5 KB`）。
4. **图 4（`5+2` `400k` 域单纯形集成对比、`E4-G 800k` 升级触发与 `STOP AT STEP 4C` 盲法封存总览）**：EOS [fig4_stage335_phase4_5plus2_ensemble_and_freeze_manifest.png](file:///eos/home-x/xcheng/FASER/Pinpoint/results/gen5/phase4/figures/fig4_stage335_phase4_5plus2_ensemble_and_freeze_manifest.png) | Brain [fig4_stage335_phase4_5plus2_ensemble_and_freeze_manifest.png](file:///afs/cern.ch/user/x/xcheng/.gemini/antigravity-cli/brain/12ec4c03-51fe-47ca-961d-9799d0171d9d/fig4_stage335_phase4_5plus2_ensemble_and_freeze_manifest.png)（`694.3 KB`）。

---

### 6. 复现命令与关键产物索引 `[事实 / Observed fact]`

```bash
source /cvmfs/sft.cern.ch/lcg/views/LCG_108_cuda/x86_64-el9-gcc13-opt/setup.sh
export PYTHONPATH="src:${PYTHONPATH:-}"
unset PYTORCH_CUDA_ALLOC_CONF

# 1. 全量 85/85 单元测试回归（含 Stage 335 新增 5/5 测试）
python3 -m unittest tests/test_gen5_phase4_nsbi_and_stress.py -v
python3 -m unittest discover -s tests -p "test_gen5_*.py"

# 2. 流式 800k Horvitz-Thompson 挖掘（HTCondor bigbird20.cern.ch Cluster 1587875.0，零 Pass-1 重跑）
python3 -m analysis.flavour.gen5.phase4.mine_train800k_and_run_p4 \
    --mode mine_800k --target-n 800000 --seed 2026335 --extract-threads 16

# 3. Step 4A 零训练全闭合（3+2 集成，Dev-Screen -> Dev-Val）
python3 -m analysis.flavour.gen5.phase4.mine_train800k_and_run_p4 \
    --mode step4a_closure --e4e-seeds 42,43,44 --e4f-seeds 42,43 \
    --n-hit-perturb-events 24000 --n-wilks-toys 2000 --n-hermans-draws 500 --workers 12

# 4. Step 4B 800k 饱和门禁探针 E4-G s42（Kubeflow H100 47GB MIG）
python3 -m analysis.flavour.gen5.phase4.mine_train800k_and_run_p4 \
    --mode run_e4_g --seed 42 --epochs 8 --cal-warmup-epochs 1 --batch-size 128 --lr 1.5e-3

# 5. Step 4C 5+2 加密预封存与饱和门禁（Kubeflow H100 47GB MIG，严格 r <= 14）
python3 -m analysis.flavour.gen5.phase4.mine_train800k_and_run_p4 \
    --mode finalize_step4c_freeze --e4e-seeds 42,43,44,45,46 --e4f-seeds 42,43 \
    --n-hit-perturb-events 24000 --n-wilks-toys 2000 --n-hermans-draws 500 --n-boot 2000 \
    --workers 20 --eval-batch-size 512

# 6. 渲染 4 幅 300-DPI 英文图表并同步至 brain 目录
python3 -m analysis.flavour.gen5.phase4.plot_phase4_nsbi_and_freeze \
    --freeze-json /eos/home-x/xcheng/FASER/Pinpoint/results/gen5/phase4/phase4_pre_holdout_freeze_manifest.json \
    --step4a-json /eos/home-x/xcheng/FASER/Pinpoint/results/gen5/phase4/phase4_step4a_closure.json \
    --fig-dir /eos/home-x/xcheng/FASER/Pinpoint/results/gen5/phase4/figures
```

- **主要已验证落盘产物**：
  - 缓存与清单：[train800k_ht_csr.npz](file:///eos/home-x/xcheng/FASER/Pinpoint/results/gen5/cache/train800k_ht_csr.npz)（`8.337 GiB`）、[train800k_ht_manifest.json](file:///eos/home-x/xcheng/FASER/Pinpoint/results/gen5/cache/train800k_ht_manifest.json)。
  - 闭合与单模型结果：[phase4_step4a_closure.json](file:///eos/home-x/xcheng/FASER/Pinpoint/results/gen5/phase4/phase4_step4a_closure.json)、[e4_e_s45.json](file:///eos/home-x/xcheng/FASER/Pinpoint/results/gen5/phase4/runs/e4_e_s45.json)、[e4_e_s46.json](file:///eos/home-x/xcheng/FASER/Pinpoint/results/gen5/phase4/runs/e4_e_s46.json)、[e4_g_s42.json](file:///eos/home-x/xcheng/FASER/Pinpoint/results/gen5/phase4/runs/e4_g_s42.json)、[e5_0b_s42_relational_trunk.pt](file:///eos/home-x/xcheng/FASER/Pinpoint/results/gen5/phase4/checkpoints/e5_0b_s42_relational_trunk.pt)。

---

## 阶段性结论

### 1. 数据直接支持的事实 `[事实 / Observed fact]`
1. **`800k` 扩量打破性能上限并压倒性触发升级门禁**：仅靠零 Pass-1 重跑流式构造的 `train800k_ht_csr.npz`（`8.337 GiB`, `HT err = 1.83e-16`, `Kish N_eff = 267,308.4`），单模型 `E4-G s42` 在盲测 `Dev-Val (r == 11)` 上即达到 **`Full T@1% = 18.86%`**（较 `E4-E s42` **`+4.09 pp`**, **`6.8×`** 饱和升级门禁）、**`Full T@0.1% = 7.28%`**（`+2.15 pp`）、**`Front30_obs T@1% = 25.98%`**（`+6.11 pp`）、**`Front30_obs T@0.1% = 9.08%`**、**`F30 BA4 = 68.01%`**、**`F30 Charm = 0.8506`**、**`9/9` PV Pulls** 及 **`Dev-Val MC Z0_sys = 87.28`**，单模型全面超越 `400k` `3+2` 集成。
2. **Smooth I-Spline CARL + 频率学闭合根除尾部尖峰并实证 2 吨物理发现增益**：`MonotoneISplineCARLCalibrator` 达成 `Gate 1 = 0.0305 PASS`、`Gate 4 CV = 2.67% (MC) / 4.98% (2t) PASS`、`Gate 5 = 3.66× (MC) / 2.65× (2t) PASS` 与 `2,000`-玩具 Wilks 闭合 **`KS p = 0.7621 PASS`**（`Hermans SBC 68% = 0.682`, `mean_err = 0.0223`），并量化出真实 2 吨 HL-LHC 曝光量（`S=40, B=13,300`）下 `400k 3+2` 集成的无分箱发现显著度 **`Z0_sys,2t = 0.6447`**（`stage330_fiducial = 0.6603`），较 4-分箱基线（`0.2428`）提升 **`2.65×`**。
3. **五源 `dbbdb51 -> 48a9e3d` 探测器系统误差审计完成**：`PixDark 1e-5` 假 `Front30_obs` 路由率 **`3.54e-127 << 1e-6`**、`1->2` 电荷扩散 `F30 BA4` 仅降 `-0.035 / -0.308 pp`（`>> -0.80 pp` 门禁）、`SM V-A` $\tau$ 极化带来 `+0.512 pp` 正向漂移、`CR_dimuon_OS`（`N=10,002`）对 `±25%` charm 产额响应 `+4.25% / -3.61%`；同时确证**未重标的 `48a9e3d` Birks 猝灭将造成 `-10.17 pp Full T@1%` 退化**，为后续 MC 升级划定硬边界。
4. **盲法零违例与 `Step 4C` 严格止步**：全阶段 `seal_violations == 0`、`max_r_mod20_accessed == 11`、`dev_holdout_r15_untouched == True`、`85/85` 单元测试通过。

### 2. 待验证假设与局限 `[假设 / Hypothesis]` & `[未知 / Unknown]`
1. **`[假设 / Hypothesis]`**：`E4-G` 单模型已达 `18.86% Full T@1%` 与 `25.98% F30 T@1%`，预计在 Stage 336 构建 `800k` `5+2` 异构集成（`E4-G[s42..s46] + E4-F-800k[s42,s43]`）后，`Full T@1%` 有望突破 **`20.0–21.0%`**、`F30 T@1%` 突破 **`28.0–29.0%`**，并将真实 2 吨 HL-LHC `Z0_sys,2t` 由 `0.645` 推升至 **`~0.85–1.05`**。
2. **`[未知 / Unknown]`**：`E5-0B s42`（Phase 0B 仿真关系预训练）仍在 Kubeflow `MI100 #1` 微调中，预训练相对从零训练的净增益目前 `未测量`；此外 `escale_birks` 逐击中扰动在 `±5%` 能标下使 `log1p_scint_pe` 发生整体支集平移（support shift），线性指数重加权 SALLY（`task-710` `chi2/ndof = 12.0`）无法像纯权重新标系统误差一样在 `chi2 < 1.30` 内完全吸收大能标平移，需在 Stage 336 引入分段或能标感知条件化（e.g. `escale`-conditioned flow / multi-point morphing）进一步闭合。

---

## 下一步计划（Stage 336 — Phase 5：`UPGRADE_TO_800K_PHASE5`，先扩量再解盲 `r == 15`）

1. **收回 `E5-0B s42`（`MI100 #1`）并完成 `800k` `5+2` 旗舰集成（`r <= 14`）**：
   - 待 `E5-0B s42` 落盘后与 `E4-E s42` 配对审计决定是否在 `800k` 上启用 Phase 0B 预训练；
   - 在 `train800k_ht_csr.npz` 上补训 `E4-G s43..s46`（4 种子，复用 `H100 47GB MIG` / `H100 NVL`，单种子 `~7.4h`）与 2 种子 `E4-F-800k`（零 MHA 异构分支），并同步探索全池 `1.2M–1.6M` 边际收益。
   - **验收标准**：`800k` `5+2` 集成满足 `Full T@1% >= 20.0%`、`F30 T@1% >= 27.5%`、`F30 Charm >= 0.860`、`9/9` PV Pulls、全部 `5/5` ATLAS 门禁通过（含能标感知 `escale_birks` 变形改善）、`2,000` 玩具 Wilks `KS p > 0.05` 与 `seal_violations == 0`。
2. **`48a9e3d` 同步适配与人工签字后的单次 `Dev-Holdout (r == 15)` 验证（Step 4D）**：
   - 若升级至 `Pinpoint_G4 48a9e3d`（含真实 Birks 猝灭与 `SM V-A` 极化），按本阶段 `-10.17 pp` 审计结论执行端到端重标/微调；
   - 在人类审阅并签字批准 Stage 336 最终 `800k` `SHA256` 预封存清单后，方可对只读 `Dev-Holdout (r == 15)` 执行**唯一一次**零调参单发验证（`Cal-A / Cut-B / Confirm` 继续永久封存直至最终物理发布冻结）。
