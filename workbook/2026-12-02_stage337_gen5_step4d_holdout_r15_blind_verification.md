# Stage 337 报告：Pinpoint-Gen5 Step 4D 单发零调参 `Dev-Holdout (r == 15)` 独立盲测验证（`252,000` 未见事例全链路闭合）

**单发盲测与永久封存声明（`SealAuditGuard` — 严格零事后调参）**：经人类正式批准 Stage 336 路径 A（`#522`）及独立审计 Gate I `[PRE-LAUNCH APPROVED]`（`#536`）后，本阶段在分支 `feat/stage337-gen5-step4d-holdout-r15`（基线 commit `c737903`，对 Stage 331–336 全部冻结源码保持 **`FROZEN_DIFF_BYTES = 0`**）上对官方 Bonn `Pinpoint_G4` `MC 10085-10088` 未见保留集 **`Dev-Holdout (r = chunk_id % 20 == 15, N = 252,000, 252 chunks)`** 执行**唯一一次、零重训、零重拟、零改阈值的盲测验证**。全部 `13/13` 模型权重与 `8/8` `Dev-Screen (r == 10)` 锁定产物直接反序列化自密码学封存父清单 [phase5_pre_holdout_freeze_manifest.json](file:///eos/home-x/xcheng/FASER/Pinpoint/results/gen5/phase5/phase5_pre_holdout_freeze_manifest.json)（`parent_manifest_sha256 = ab44f17b4286cc7ed2d4a3d98bb850880c968acb0711e473b29f591dbe1ed204`）。所有产出文件均执行只读锁死（`chmod 0o444`），满足 **`seal_violations = 0`**、**`permanent_seal_intact = True`**、**`unique_r_mod20 = [15]`** 与 4 家族实时 **`live_gate_a_diff = 0.0`**。对永久封存分割 **`Cal-A (r = 16..17)`、`Cut-B (r = 18..19)`、`Confirm (shards/100..149)`、`sealed_truth_meta/`** 以及废弃样本 `MC 10081-10084` / `v6_clean_v3` 执行 **0 次读取与访问**，其全部指标均为 **`未测量`**；且在结果揭晓后严格遵守预注册科学规范（§3.1），**未对 `r == 15` 进行任何事后调参或重跑**。

**认识论标签规范**：全文核心论断显式标注 `[事实 / Observed fact]`、`[文献支持推论 / Literature-supported inference]`、`[假设 / Hypothesis]` 或 `[未知 / Unknown]`。

---

## 阶段目标

验证 Stage 336 密码学锁定的 **`13`-模型四家族 `800k` 集成与统一鞅闭合 NSBI 引擎**能否在从未接触过的独立保留样本 **`Dev-Holdout (r == 15)`** 上实现零退化泛化，严格对照开盲前预注册的 **21 项验收标准**（见预注册方案 [stage337_step4d_holdout_protocol.md](file:///afs/cern.ch/user/x/xcheng/.gemini/antigravity-cli/brain/12ec4c03-51fe-47ca-961d-9799d0171d9d/scratch/stage337_step4d_holdout_protocol.md)）：

1. **零冻结修改与双钥匙防误触互锁**：不改动任何 Stage 331–336 源码，新建 `src/analysis/flavour/gen5/step4d_holdout/` 独立隔离包，强制 `--i-confirm-human-holdout-authorization` 与 `verify_freeze_manifest_integrity(check_checkpoint_files=True)` 双重互锁，先通过 4 项上线前测试（含 `Dev-Val r == 11` 比特级零重拟复现 `unified_g_cal_hash == 040429f1a4405c2e...`）再触达 `r == 15`。
2. **全链路零调参单发盲测**：在 `Dev-Holdout (r == 15)` 上完成 IEEE-754 严格 FP32（`allow_tf32 = False`）实时 `13/13` 推理、逐域/逐家族分类与 `9/9` 冻结 EB 顶点 Pull 检验、锁定 `Tong NP (delta=0.05)` 与 `Conformal CRC` 无分布假阳性率门禁、`24,000` 事例实时 `5`-系统误差压力审计与盲测 `Gate 3`、单一统一 `g_cal_ho` 下的 ATLAS `5`-门禁与双口径 `Z0_sys`（同步交叉核验 `10`-冗余主引擎与 `7`-冗余纯清单零重拟引擎）、`2,000`-玩具 Wilks 与 `1,000`-抽样 Hermans SBC。
3. **透明审计与零事后修饰**：若任何预注册指标出现 WARN / INVESTIGATE，仅做只读归因诊断，原样记录并移交下阶段（如 `Cal-A` 阶段），严禁事后修改 `r == 15` 结论。

---

## 工作内容

### 1. 隔离包实现、双钥匙互锁与 Gate I 上线前 `98/98` 测试验证

1. **新增 Step 4D 模块（`FROZEN_DIFF_BYTES = 0` vs `c737903`）**：
   - `src/analysis/flavour/gen5/step4d_holdout/` 下 [__init__.py](file:///eos/home-x/xcheng/FASER/Pinpoint/PinpointAnalysis/src/analysis/flavour/gen5/step4d_holdout/__init__.py)、[holdout_io.py](file:///eos/home-x/xcheng/FASER/Pinpoint/PinpointAnalysis/src/analysis/flavour/gen5/step4d_holdout/holdout_io.py)（`HoldoutFastCSRShard` 硬断言 `all(chunk_id % 20 == 15)` 否则抛出 `SealViolationError`，完全继承冻结 `FastCSRShard` 的 `include_truth=False` 与 3 通道 DAMPE 侧翼计算）、[pack_holdout_r15_csr.py](file:///eos/home-x/xcheng/FASER/Pinpoint/PinpointAnalysis/src/analysis/flavour/gen5/step4d_holdout/pack_holdout_r15_csr.py)（复用既有 `libfast_rdf_extractor.so` 并行打包 `r == 15` 写入只读 `0o444` 缓存）、[evaluate_holdout_r15.py](file:///eos/home-x/xcheng/FASER/Pinpoint/PinpointAnalysis/src/analysis/flavour/gen5/step4d_holdout/evaluate_holdout_r15.py)（核心 `run_frozen_manifest_evaluation` 同时服务 `T3` `Dev-Val` 比特复现与 `r == 15` 单发盲测，锁定单次集成 EB `scale_pv_mm` 乘子防二次叠加）与 [plot_step4d_holdout_r15.py](file:///eos/home-x/xcheng/FASER/Pinpoint/PinpointAnalysis/src/analysis/flavour/gen5/step4d_holdout/plot_step4d_holdout_r15.py)。
   - 上线前强制单元测试 [test_gen5_step4d_holdout_r15.py](file:///eos/home-x/xcheng/FASER/Pinpoint/PinpointAnalysis/tests/test_gen5_step4d_holdout_r15.py)（`T1` 双钥匙互锁与 1 字符篡改拒绝、`T2` `12/12` 永久封存路径在 `allow_untouched_holdout=True` 下仍强阻断、`T3` `Dev-Val r == 11` 比特级零重拟复现 `unified_g_cal_hash == 040429f1a4405c2e...` 及实机重载误差 `s_np = 1.43e-5 / scale_pv = 4.53e-6 / Gate-A = 0.0`、`T4` 合成 `r == 15` 模数护栏），经独立审计达成 **`4/4 OK`**（全套 Gen5 **`98/98 PASS`**，`py_compile -W error::SyntaxWarning` 零警告），签发 Gate I `[PRE-LAUNCH APPROVED]`。

### 2. 两步零风险单发盲测执行与 Gate II 独立审计

1. **Step 1（`lxplus905` 本地 `24` 线程打包 `dev_holdout_csr.npz`, `279.8 s`）**：执行 `pack_holdout_r15_csr.py --i-confirm-human-holdout-authorization --threads 24`，从官方 Bonn ROOT 文件无错抽提全部 **`252` 个 `r == 15` chunk（`252,000` 事例：`229,002` 本底、`22,998` $\nu_\tau$、`8,555` `Front30_obs`）**，输出 `chmod 0o444` 只读文件 [dev_holdout_csr.npz](file:///eos/home-x/xcheng/FASER/Pinpoint/results/gen5/cache/dev_holdout_csr.npz)（`1,529,724,076 B` = `1.530 GB`，`SHA256 = b4777e5522d06bb3e3eebac5dfe6ee0783849a2ad4d2612e960a54233b617eee`），核验 `102` 键模式与 `dev_val_csr.npz` 完全一致、与 `dev_holdout_index.parquet` 100% 一对一匹配（[pack_holdout_r15_provenance.json](file:///eos/home-x/xcheng/FASER/Pinpoint/results/gen5/step4d_holdout_r15/pack_holdout_r15_provenance.json)）。
2. **Step 2（Kubeflow `NVIDIA H100 NVL MIG 3g.47gb` 单发盲测，`5,918.84 s` = `98.6 min`）**：提交 `~/condor/Pinpoint/stage337_step4d/kf_step4d_holdout_r15_h100.json`（`job.batch/gen5-step4d-holdout-r15-h100` / `pod/gen5-step4d-holdout-r15-h100-rhwxh`，结束后已干净删除，`0` 残留 Kubeflow/HTCondor 作业），在严格 FP32（`allow_tf32 = False`）下完成全部 `13/13` 实时推理、`24,000` 事例实时 `5`-系统误差微扰、`4` 种子 `Dev-Screen` 标定重建、`2,000` Wilks 玩具与 `1,000` Hermans SBC 抽样，落盘只读 `0o444` 产物 [step4d_holdout_r15_results.json](file:///eos/home-x/xcheng/FASER/Pinpoint/results/gen5/step4d_holdout_r15/step4d_holdout_r15_results.json)（`38,595 B`, `results_content_sha256 = c5aa7fb7c598f977d27e8375f05051bbc32ac57c9c5d73c5b6f7c2741d6da726`）与 [holdout_r15_preds.npz](file:///eos/home-x/xcheng/FASER/Pinpoint/results/gen5/step4d_holdout_r15/holdout_r15_preds.npz)（`84,303,307 B`）。
3. **Gate II 独立密码学、只读归因与视觉终审**：独立重算验证全部 SHA256 链条、完成 `G1 = 0.0623` / `G2_adj = 1.7274` 的严格只读逐事例/逐 bin 归因，并对 3 幅 300-DPI 英文图表完成逐图目视及 `cmp -s` 字节一致签字。

---

## 详细数据

### 1. 预注册 21 项泛化验收总表（`Dev-Val r == 11` vs 盲测 `Dev-Holdout r == 15`，**`19/21` PASS**） `[事实 / Observed fact]`

| 编号与预注册验收项（开盲前锁死） | `Dev-Val (r == 11)` 基准 | 预注册 `r == 15` PASS 阈值 | **盲测 `Dev-Holdout (r == 15)` 实测** | 泛化差 $\Delta (r15 - r11)$ | 验收判定 |
| :--- | :---: | :---: | :---: | :---: | :---: |
| 1. 盲法与真值不变性（`seal`, `Gate-A`, `r`） | `0`, `0.0`, `[11]` | `0`, `0.0`, `[15]` | **`seal=0, Gate-A=0.0 (4/4 家族), r=[15]`** | 精确一致 | **PASS** |
| 2. `Full-Target T@1% FPR` | `21.53%` | `>= 20.5%` | **`21.41%`**（`HeadA 21.41%`） | `-0.12 pp` | **PASS** |
| 3. `Full-Target T@0.1% FPR` | `9.14%` | `>= 8.2%` | **`9.05%`** | `-0.09 pp` | **PASS** |
| 4. `Full-Target BA4`（`NLL`） | `57.87%` (`0.6540`) | `>= 57.0%` | **`57.67%`** (**`0.6537`**) | `-0.20 pp` (`-0.0003`) | **PASS** |
| 5. `Front30_obs T@1% FPR`（`T@0.1%`） | `29.58%` (`13.15%`) | `>= 26.5%` | **`30.35%`**（**`15.59%`**！） | **`+0.77 pp`** (`+2.44 pp`) | **PASS** |
| 6. `Front30_obs BA4`（`NLL`） | `70.34%` (`0.4203`) | `>= 68.5%` | **`70.81%`** (**`0.4055`**) | **`+0.47 pp`** | **PASS** |
| 7. `Front30_obs W184` / `Charm Head` AUROC | `0.8694` / `0.7683` | `>= 0.850` / `>= 0.740` | **`0.8601`** / **`0.7859`** | `-0.0093` / **`+0.0176`** | **PASS** |
| 8. `ScintOnly_obs T@1% FPR`（`BA4`） | `21.04%` (`58.85%`) | `>= 20.0%` | **`20.74%`** (`58.60%`) | `-0.30 pp` | **PASS** |
| 9. `Front30_obs PV XY` / `\|dZ\|` 中位误差 | `0.188` / `1.667 mm` | `<= 0.200` / `<= 1.85 mm` | **`0.1998 mm`** / **`1.639 mm`** | `+0.012` / `-0.028 mm` | **PASS** |
| 10. 冻结 EB Student-$t(\nu=3)$ `PV Pulls` | `9/9` in `[0.85, 1.15]` | **`9/9` in `[0.85, 1.15]`** | **`9/9 PASS`**（全范围 **`[0.9597, 1.0982]`**） | 精确居中 | **PASS** |
| 11. 锁定 `Tong NP (delta=0.05)` 切分 | 锁死于 `r == 10` | `FPR <= alpha`（4 档） | **`4/4` 严格 `FPR <= alpha`**（见 §2.1） | 严格守界 | **PASS** |
| 12. 锁定 `Conformal CRC` 切分 | 锁死于 `r == 10` | 无显著超额（4 档 95% CI） | **`1/4` 严格 `<= alpha`、`4/4` 落于 95% CI**（见 §2.1） | 理论一致 | **PASS** |
| 13. ATLAS Gate 1（`max\|slope-1\|`） | `0.0468` | `<= 0.050`（WARN `0.05–0.06`） | **`0.0623`**（仅稀疏 `eCC_charm`，见 §3.2） | `+0.0155` (`+0.59σ`) | **INVESTIGATE** |
| 14. ATLAS Gate 2（`N_cal`-adj $\chi^2/\text{ndof}$） | `1.2527` (`raw 2.504`) | `< 1.300` | **`1.7274`**（`raw 3.4479`，仅单格 `eCC_l/pi0`，见 §3.2） | `+0.475` | **WARN** |
| 15. ATLAS Gate 3（实时盲测 `5/5` 系统误差） | `5/5 PASS`, `max 0.7069` | **`5/5 < 1.300`** | **`5/5 PASS`**（**`mean = 0.3295, max = 0.8285`**） | 稳健闭合 | **PASS** |
| 16. ATLAS Gate 4（`4` 种子稳定性） | `MC 4.12% / 2t 5.80%` | `MC <= 5.0%` (`4/4 conv`) | **`MC CV = 2.981%`**, **`2t CV = 4.201% <= 5.0%`**（`4/4 conv`！） | **双口径通过!** | **PASS** |
| 17. ATLAS Gate 5（无分箱 vs 4-分箱增益） | `3.863× (2t) / 5.399× (MC)` | `>= 3.0× (2t) / >= 4.5× (MC)` | **`3.959× (2t)`** / **`5.433× (MC)`** | **`+0.096×`** | **PASS** |
| 18. 双口径 `Z0_sys`（`10`-冗余主引擎 / `Pure-7`） | `1.0766 (2t) / 75.67 (MC)` | `2t >= 0.95σ`, `100% conv` | **`1.0986σ (2t)`** [`fid 1.0909`, `Pure-7 1.0988`] / **`75.07 (MC)`** | **`+0.0220σ (2t)`** | **PASS** |
| 19. Hermans SBC（`1,000` 抽样, `100% conv`） | `max_err = 0.0120` | `max_abs_err <= 0.030` | **`max_abs_err = 0.0117`**（`cov68=0.671, cov95=0.955`） | 精确通过 | **PASS** |
| 20. Wilks 零假设（`2,000` 玩具, `100% conv`） | `3.60%` (`ks_p=0.0036`) | 非反保守 `<= 6.0%` | **`KS p = 0.8044 PASS`**（`Z>1.645: 4.85%, Z>2.326: 0.95%`！） | **完美闭合!** | **PASS** |
| 21. `PixDark 1e-5` 假路由与扩散稳定 | `3.54e-127`, `-0.39 pp` | `< 1e-6`, `>= -0.80 pp` | **`3.52e-127`**（`0/2000` 实测）, **`F30 BA4 = -0.097 pp`** | 更稳健 | **PASS** |

---

### 2. 锁定无分布切分、冻结 EB PV Pulls、概率校准与四家族独立盲测明细 `[事实 / Observed fact]`

#### 2.1 锁定 `Tong NP (delta=0.05)` vs `Conformal CRC` 实测假阳性率与 95% Clopper-Pearson 区间（`N_bg = 229,002`, `N_sig = 22,998`）

| 名义 $\alpha$ | `Tong NP (delta=0.05)` 实测 FPR `[95% CI]` | `Tong` `<= alpha` | `Tong` 信号 TPR | `Conformal CRC` 实测 FPR `[95% CI]` | `CRC` `<= alpha` / `95% CI` 覆盖 | `CRC` 信号 TPR |
| :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `0.10` | **`0.09928`** `[0.09806, 0.10051]` | **严格 `<=`** | `49.19%` | `0.10023` `[0.09900, 0.10147]` | `CI` 覆盖（无超额） | `49.39%` |
| `0.05` | **`0.04992`** `[0.04903, 0.05082]` | **严格 `<=`** | `37.93%` | `0.05055` `[0.04966, 0.05146]` | `CI` 覆盖（无超额） | `38.16%` |
| `0.01` | **`0.00983`** `[0.00943, 0.01024]` | **严格 `<=`** | `21.15%` | `0.01013` `[0.00972, 0.01055]` | `CI` 覆盖（无超额） | `21.41%` |
| `0.001` | **`0.00082`** `[0.00071, 0.00095]` | **严格 `<=`** | `8.73%` | **`0.00093`** `[0.00081, 0.00107]` | **严格 `<=` 且 `CI` 覆盖** | `9.05%` |

> *统计学验证（`[事实 / Observed fact]`）*：`Tong NP (delta=0.05)` 以有限样本高概率 $(1-\delta)$ 边界实现 **`4/4` 严格 `FPR_ho <= alpha`**，而 `Conformal CRC` 以期望守恒边界实现 `1/4` 严格 `<= alpha` 且 **`4/4` 落入 95% Clopper-Pearson 区间（零显著超额）**，在 22.9 万独立盲测本底上教科书级印证了两种无分布控制理论。

#### 2.2 冻结 EB PV `9/9` Pulls、`probs4` 温度校准与四家族独立盲测对照（`r == 15`）
- **冻结 EB PV `9/9` Pulls（零重标定）**：
  - `Front30_obs` (`N = 8,555`)：`XY = 0.1998 mm`, `|dZ| = 1.639 mm`, pulls = **`[1.0254, 0.9862, 0.9637]` (`3/3`)**；
  - `Interm150_obs` (`N = 213`)：`XY = 6.434 mm`, `|dZ| = 51.76 mm`, pulls = **`[1.0982, 0.9793, 0.9597]` (`3/3`)**；
  - `ScintOnly_obs` (`N = 190,672`)：`XY = 4.399 mm`, `|dZ| = 44.18 mm`, pulls = **`[1.0001, 0.9987, 0.9998]` (`3/3`)**。
- **锁定温度 `T = 1.00177` 概率校准**：`Full NLL = 0.65371 -> 0.65371` (`ECE = 0.00313 -> 0.00326`, `Acc = 74.11%`)；`Front30 NLL = 0.40558 -> 0.40555` (`ECE = 0.00927 -> 0.00862`, `Acc = 84.56%`)。
- **四家族独立 `r == 15` 表现 vs 锁定 `13`-模型集成**：`E5-0B (4)` `Full T@1% = 21.33% / F30 = 30.51% / W184 = 0.8591`，`Unified (5)` `18.51% / 27.36% / 0.8524`，`AttnReg (2)` `17.29% / 24.38% / 0.8445`，`ZeroMHA (2)` `17.02% / 25.21% / 0.8432` -> **锁定 `13`-模型集成 `Full T@1% = 21.41% / F30 = 30.35% / W184 = 0.8601`**（在全目标 `Full T@1%` 与 `F30 W184` 上超越全部单家族）。

---

### 3. 盲测 NSBI 全闭合、双口径 `Z0_sys` 与 `G1/G2` 只读归因 `[事实 / Observed fact]`

#### 3.1 双口径 `Z0_sys`（`10`-冗余主引擎 vs 纯清单零重拟 `7`-冗余交叉核验）、Gate 3–5、Wilks 与 Hermans（单一统一 `g_cal_ho` `70c935c2...`）

| 统计项目（盲测 `Dev-Holdout r == 15`） | `10`-冗余主引擎（`7` 基础 + `3` SVD） | `Pure-7` 纯清单零重拟核验 | 收敛与门禁结论 |
| :--- | :---: | :---: | :---: |
| **`Physical 2-Tonne HL-LHC Z0_sys,2t` (`mc8588_exact`, `40 / 13,300`)** | **`1.0986 sigma`**（`q0 = 1.2069`, **`3.959×`** 分箱 `0.2775`, `mu_hat = 1.000 ± 1.026`, `grad = 1.73e-13`） | **`1.0988 sigma`**（`3.96×` 分箱） | **`100% conv`, Gate 5 PASS** |
| `Physical 2-Tonne HL-LHC Z0_sys,2t` (`stage330_fiducial`, `40 / 13,300`) | **`1.0909 sigma`**（`sigma_mu = 1.037`, `grad = 4.39e-13`） | **`1.0911 sigma`** | **`100% conv`** |
| **`Dev-Holdout MC-yield Asimov Z0_sys`**（非 `2t` 曝光，`22,998 / 229,002`） | **`75.07 sigma`**（**`5.433×`** 分箱 `13.82`, `grad = 1.41e-10`） | **`75.07 sigma`** | **`100% conv`, Gate 5 PASS** |
| **实时盲测 Gate 3（`5/5` 系统误差）** | **`mean = 0.3295, max = 0.8285 << 1.300`**（`escale +0.662/-0.996`, `pix_dark +0.079/0`, `w184 +0.294/-0.180`, `tau_pol +0.089/-0.065`, `flux_nc +0.542/-0.310`） | 同冻结 `morph_reg` | **ALL `5/5` PASS** |
| **Gate 4（`4` 种子 `E5-0B` 稳定性）** | `MC: [74.225, 78.189, 74.933, 78.765]` (**`CV = 2.981%`**)；`2t: [1.0486, 1.1521, 1.0804, 1.1266]` (**`CV = 4.201%`**) | `4/4` 均 `conv = True` | **双口径 PASS** |
| **`2,000`-玩具 Wilks 零假设闭合（`768.2 s`）** | **`conv = 1.000`**, **`KS p = 0.8044`** (`KS = 0.0213`), `q0_zero = 0.5515`, `Z>1.645 = 4.85%`（名义 `5.0%`）, `Z>2.326 = 0.95%`（名义 `1.0%`）, `Z>3.0 = 0.00%` | — | **PASS** |
| **`1,000`-抽样 Hermans SBC（`949.8 s`）** | **`conv = 1.000`**, **`max_abs_err = 0.0117`** (`mean_err = 0.0074`), `mean_t_uncon = 1.1000`, `mean_t_ccgv = 0.9746`, `cov@68% = 0.671`, **`cov@95% = 0.955`**（CCGV `max_err = 0.0350`） | — | **PASS** |

#### 3.2 `Gate 1 (0.0623)` 与 `Gate 2_adj (1.7274)` 严格只读归因（`#544`/`#545` 独立互证，零事后调参）
1. **`Gate 1 = 0.0623`（仅源于最稀疏过程有限样本涨落）**：`4/5` 过程严格通过 `<= 0.050`（`eCC_light = 0.9742`, `muCC_light = 1.0060`, `muCC_charm = 1.0198`, `NC = 1.0294`）；唯一超阈过程为最稀有本底 **`eCC_charm`**（`N_bkg = 2,838`, `Kish_Neff = 365.7`），斜率 **`1.0623 ± 0.0187`**（200 次自助法标准误），相对 `Dev-Val (1.0468)` 仅偏移 **`+0.0155`（`+0.59σ` 两样本涨落）**。
2. **`Gate 2_adj = 1.7274`（局域化于单个 `ndof = 3` 格子）**：`15` 格中位数仅 `1.810`（修正后 **`0.907 < 1.00`**），`14/15` 格与 `Dev-Val` 高度一致。唯一异常跳升为 **`eCC_light | pi0_em_frac`**（`0.580 -> 13.469`, `+12.89`, `ndof = 3`），与 `eCC_light` 鞅均值 `E[e^g] = 1.1831 ± 0.0460 (+3.98σ, Kish_Neff = 645.6)` 同源——均由 `14` 例 `g > 5.0` 的 `eCC_light` 极端尾事例（`top-10` 权重占比 `9.37%`，剔除仅 `20/25,184 [0.079%]` 即回归 `1.0203`）集中落入 `pi0 = 0`（`12` 例）与第 3 格（`2` 例、`#1` 事例 `g = 6.034, r = 417.4`）所致；仅排除该单格后 `mean = 2.589`（**`G2_adj = 1.297 < 1.30`**），与 `Dev-Val (1.253)` 一致。
3. **对下游频率学推断零影响**：因 NSBI 剖面似然逐通道归一化过程密度并剖面化本底速率冗余，该局域尾涨落未对 `Wilks (KS p = 0.8044)`、`Hermans (max_err = 0.0117)`、`Gate 3 (max = 0.829)`、`Gate 4 (MC 2.98% / 2t 4.20%)` 或 `Z0_sys,2t (1.0986)` 造成任何反保守退化。

---

### 4. 盲测 `r == 15` 五源 `Pinpoint_G4` (`dbbdb51 -> 48a9e3d`) 系统误差压力审计 `[事实 / Observed fact]`

| 系统误差源（`24,000` 实时逐击中扰动 + `252,000` 精确重加权） | `Delta Full T@1%` (`+1s` / `-1s`) | `Delta F30 T@1%` | `Delta F30 BA4` | `Delta F30 Charm` | 盲测门禁 / 控制区响应 |
| :--- | :---: | :---: | :---: | :---: | :--- |
| **1. `escale_birks`** | `-4.69` / `-12.11 pp`；**未重标 `48a9e3d` Birks: `-16.65 pp`** | `-5.64 pp`；**Birks: `-18.91 pp`** | `+0.68 pp`；**Birks: `-14.05 pp`** | `-0.0157` | **盲测 Gate 3 = `0.8285 PASS`**；与 `r==11` 一致确认升级 `48a9e3d` 必须重训 |
| **2. `pix_dark_diff`** | `+0.55 pp` | `+1.16 pp` | `-0.097 pp`（`+1s 35%`: **`-0.061 pp`**） | `-0.0046` | **假 `F30` 路由率 = `3.52e-127 << 1e-6 PASS`**（`0/2000` 实测）；**`BA4 >= -0.80 pp PASS`**；**Gate 3 = `0.0785 PASS`** |
| **3. `w184_charm_frag`** | `-0.54` / `+0.37 pp` | `-0.50` / `+1.00 pp` | `-0.14 pp` | `-0.0040` | `CR_dimuon_OS` (`N = 9,631`) 响应 `+4.40% / -3.71%`；**Gate 3 = `0.2370 PASS`** |
| **4. `tau_pol_va`** | **`+0.534` / `-0.534 pp`** | `-0.200` / `+0.202 pp` | `-0.037 pp` | `-0.0021` | 精确无偏 `mean(w) = 1.000000`；**Gate 3 = `0.0774 PASS`** |
| **5. `flux_nc_tail`** | `-0.15` / `+0.15 pp` | `0.00` / `-0.17 pp` | `-0.90 pp` | `+0.0034` | **Gate 3 = `0.4259 PASS`** |

---

### 5. 完整密码学溯源链、3 幅 300-DPI 英文图表与复现命令 `[事实 / Observed fact]`

#### 5.1 端到端密码学不可变溯源链（全部 `0o444` 只读锁死）
- **父封存清单（Stage 336）**：`ab44f17b4286cc7ed2d4a3d98bb850880c968acb0711e473b29f591dbe1ed204`（[phase5_pre_holdout_freeze_manifest.json](file:///eos/home-x/xcheng/FASER/Pinpoint/results/gen5/phase5/phase5_pre_holdout_freeze_manifest.json)）
- **盲测数据缓存（`r == 15`）**：`b4777e5522d06bb3e3eebac5dfe6ee0783849a2ad4d2612e960a54233b617eee`（[dev_holdout_csr.npz](file:///eos/home-x/xcheng/FASER/Pinpoint/results/gen5/cache/dev_holdout_csr.npz), `1.530 GB`, `0o444`）
- **盲测统一 `g_cal_ho` 摘要**：`70c935c2d690eb07bbed20170b5084b68223d6a651d7ba4f9eb0a363e5ac7582`（bytes `09b2c53744bf06da...`）
- **盲测最终结果清单**：`c5aa7fb7c598f977d27e8375f05051bbc32ac57c9c5d73c5b6f7c2741d6da726`（[step4d_holdout_r15_results.json](file:///eos/home-x/xcheng/FASER/Pinpoint/results/gen5/step4d_holdout_r15/step4d_holdout_r15_results.json), `38,595 B`, `0o444`）

#### 5.2 3 幅 300-DPI 英文阶段图表（经 Gate II 目视与 `cmp -s` 字节一致签字）
1. **图 1（`Dev-Val r==11` vs 盲测 `Dev-Holdout r==15` 泛化对照、`9/9` 冻结 EB Pulls、`Tong NP`/`Conformal CRC` 切分与四家族分解）**：EOS [fig1_stage337_holdout_r15_vs_devval_generalization.png](file:///eos/home-x/xcheng/FASER/Pinpoint/results/gen5/step4d_holdout_r15/figures/fig1_stage337_holdout_r15_vs_devval_generalization.png) | Brain [fig1_stage337_holdout_r15_vs_devval_generalization.png](file:///afs/cern.ch/user/x/xcheng/.gemini/antigravity-cli/brain/12ec4c03-51fe-47ca-961d-9799d0171d9d/fig1_stage337_holdout_r15_vs_devval_generalization.png)（`742,575 B`, `4773×3154`）。
2. **图 2（盲测 `r==15` ATLAS 五大门禁、`5/5` 实时 Gate 3 二次变形、Gate 4 双口径与 `10`-冗余 / `Pure-7` 双口径 `Z0_sys`）**：EOS [fig2_stage337_holdout_r15_atlas_5gate_closure.png](file:///eos/home-x/xcheng/FASER/Pinpoint/results/gen5/step4d_holdout_r15/figures/fig2_stage337_holdout_r15_atlas_5gate_closure.png) | Brain [fig2_stage337_holdout_r15_atlas_5gate_closure.png](file:///afs/cern.ch/user/x/xcheng/.gemini/antigravity-cli/brain/12ec4c03-51fe-47ca-961d-9799d0171d9d/fig2_stage337_holdout_r15_atlas_5gate_closure.png)（`608,619 B`, `4773×3154`）。
3. **图 3（盲测 `2,000`-玩具 Wilks、`1,000`-抽样 Hermans SBC、`r==11` vs `r==15` 五源系统误差响应与密码学签字总览卡）**：EOS [fig3_stage337_holdout_r15_wilks_hermans_and_signoff.png](file:///eos/home-x/xcheng/FASER/Pinpoint/results/gen5/step4d_holdout_r15/figures/fig3_stage337_holdout_r15_wilks_hermans_and_signoff.png) | Brain [fig3_stage337_holdout_r15_wilks_hermans_and_signoff.png](file:///afs/cern.ch/user/x/xcheng/.gemini/antigravity-cli/brain/12ec4c03-51fe-47ca-961d-9799d0171d9d/fig3_stage337_holdout_r15_wilks_hermans_and_signoff.png)（`747,224 B`, `4774×3154`）。

#### 5.3 核心复现命令（注：单发盲测已完成且产物锁为 `0o444`，以下命令仅作可追溯审计记录）
```bash
source /cvmfs/sft.cern.ch/lcg/views/LCG_108_cuda/x86_64-el9-gcc13-opt/setup.sh
export PYTHONPATH="src:${PYTHONPATH:-}"
unset PYTORCH_CUDA_ALLOC_CONF

# 1. 全量 98/98 单元测试（含 Step 4D 上线前 4/4，严格零读取 r == 15）
python3 -m unittest tests/test_gen5_step4d_holdout_r15.py -v
python3 -m unittest discover -s tests -p "test_gen5_*.py"

# 2. Step 1: 打包 dev_holdout_csr.npz（lxplus905, 24 线程, 279.8s, chmod 0o444）
python3 -m analysis.flavour.gen5.step4d_holdout.pack_holdout_r15_csr \
    --i-confirm-human-holdout-authorization --threads 24

# 3. Step 2: 单发零调参盲测评估（Kubeflow H100 47GB MIG, 5,918.84s, FP32 allow_tf32=False）
python3 -m analysis.flavour.gen5.step4d_holdout.evaluate_holdout_r15 \
    --i-confirm-human-holdout-authorization --n-hit-perturb-events 24000 \
    --n-wilks-toys 2000 --n-hermans-draws 1000 --workers 16 --eval-batch-size 512

# 4. 渲染 3 幅官方 300-DPI 英文图表并同步至 brain 目录
python3 -m analysis.flavour.gen5.step4d_holdout.plot_step4d_holdout_r15 \
    --brain-dir /afs/cern.ch/user/x/xcheng/.gemini/antigravity-cli/brain/12ec4c03-51fe-47ca-961d-9799d0171d9d
```

---

## 阶段性结论

### 1. 数据直接支持的事实 `[事实 / Observed fact]`
1. **单发零调参盲测泛化获得压倒性验证（`19/21` 预注册标准 PASS）**：在从未见过的 `252,000` 例 `Dev-Holdout (r == 15)` 上，冻结的 `13`-模型四家族 `800k` 集成展现出几乎零泛化衰减，多项关键硅区指标甚至反超 `Dev-Val (r == 11)`：**`Full T@1% = 21.41%`**（`-0.12 pp`）、**`Full T@0.1% = 9.05%`**（`-0.09 pp`）、**`Front30_obs T@1% = 30.35%`**（历史首次突破 `30%`！`+0.77 pp`）、**`Front30_obs T@0.1% = 15.59%`**（`+2.44 pp`）、**`Front30_obs BA4 = 70.81%`**、**`F30 Charm Head = 0.7859`**、**`F30 PV XY = 0.1998 mm / |dZ| = 1.639 mm`** 与 **`9/9` 冻结 EB PV Pulls 全部居中**（`[0.960, 1.098]`）。
2. **无分布切分、系统误差二次变形与频率学推断全数一次通过**：锁定 `Tong NP (delta=0.05)` 达成 `4/4` 严格 `FPR <= alpha`，`Conformal CRC` `4/4` 落入 95% Clopper-Pearson 区间；实时盲测 `Gate 3` **`5/5` 全通（`max = 0.8285 << 1.30`）**；`Gate 4` 双口径通过（`MC 2.981%`, **`2t 4.201% <= 5.0%`**）；`Gate 5` 与双口径 **`Physical 2t HL-LHC Z0_sys,2t = 1.0986 sigma`（`3.959×` 分箱，`Pure-7 = 1.0988`, `conv = True`）** 甚至高于 `Dev-Val (1.0766)`；**`2,000`-玩具 Wilks 完美闭合（`KS p = 0.8044`, `Z>1.645 = 4.85%`, `Z>2.326 = 0.95%`）**；**`1,000`-抽样 Hermans SBC 精确闭合（`max_err = 0.0117`, `cov@95% = 0.955`）**；`PixDark 1e-5` 假路由率 `3.52e-127 << 1e-6`。
3. **两项诊断预警完成精确只读归因且零影响下游统计**：`G1 = 0.0623` 仅源自最稀疏本底 `eCC_charm`（`N = 2,838`）的 `+0.59σ` 抽样涨落；`G2_adj = 1.7274` 局域化于单个 `ndof = 3` 格子 `eCC_light | pi0_em_frac = 13.469`（`14` 例 `g > 5.0` 尾事例引起，剔除单格即 `1.297 < 1.30`），对 `Wilks / Hermans / Z0_sys,2t` 无任何反保守影响。
4. **永久封存边界丝毫无损**：`Cal-A (r = 16..17)`、`Cut-B (r = 18..19)`、`Confirm (shards/100..149)`、`sealed_truth_meta/` 保持 `0` 读取（`seal_violations = 0`, `permanent_seal_intact = True`），`98/98` Gen5 单元测试通过。

### 2. 面向后续正式物理发布的推论与假设 `[文献支持推论 / Literature-supported inference]` & `[假设 / Hypothesis]`
1. **`[文献支持推论 / Literature-supported inference]`**：本阶段在盲测 `r == 15` 上同时观测到 `Tong NP` `4/4` 严格守界、`Conformal CRC` `4/4` 95%-CI 覆盖、`Wilks KS p = 0.804` 与 `Hermans max_err = 0.0117`，证实 Pinpoint-Gen5 整套端到端无分箱 NSBI 统计管线已达到实验物理盲测发表级稳健度。
2. **`[假设 / Hypothesis]`**：在未来正式物理分析中启用双倍规模的独立校准层 **`Cal-A (r in {16, 17}, N_cal ~ 500k)`**（并辅以分过程 `Kish N_eff` 尾限防单事例放大）后，预计有限校准方差因子 $1 + N_{\text{val}}/N_{\text{cal}}$ 将从 `2.00` 降至 `~1.50`，同时消除 `eCC_light` 高尾 `14` 事例方差，使 `Gate 1` 与 `Gate 2_adj` 在最终独立确认层全部稳定通过。

---

## 下一步计划（面向正式物理发布冻结与 `Pinpoint_G4 48a9e3d` 升级）

1. **保持 `Cal-A / Cut-B / Confirm` 永久封存，规划下一代物理样本升级**：
   - 本次 `MC 10085-10088`（`dbbdb51`）算法架构与统计引擎已完成 `Dev-Holdout (r == 15)` 独立盲测闭环认证；鉴于五源系统误差审计在 `r == 11` 与 `r == 15` 上一致证实未重标 `48a9e3d` Birks 猝灭会导致 `-16.65 pp Full T@1%` 退化，下一步应待官方升级至 `Pinpoint_G4 48a9e3d`（含真实 Birks 猝灭与 `SM V-A` $\tau$ 极化）完整模拟样本后，直接复用本套已认证的 `E5-0B-800k` 预训练 + 四家族 SWA 架构与统一 NSBI 闭合管线进行端到端重训。
   - **可选 `Cal-A (r in {16, 17})` / `Cut-B (r in {18, 19})` 最终发布冻结**（须人类明确另行授权）：若需对当前 `dbbdb51` 样本出具最终技术设计报告（TDR）标定数字，可在 `Cal-A`（`~500k`）上锁定最终 CARL 标定器与 `Kish` 尾限、在 `Cut-B` 上锁定最终工作点，并在最终物理发布前执行**唯一一次 `Confirm` 确认**。
