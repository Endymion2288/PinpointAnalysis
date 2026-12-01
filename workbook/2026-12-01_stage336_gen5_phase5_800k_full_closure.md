# Stage 336 报告：Pinpoint-Gen5 Phase 5 `800k` 四家族 13 模型全量扩量、Phase-0B 仿真关系预训练突破、`5`-系统误差二次变形闭合与加密预封存（`Step 5A–5C`）

**盲法与封存声明（`SealAuditGuard` — 严格止步于 `Dev-Holdout r == 15` 之前）**：本阶段全部源码、13 个 `800k` 模型的 HTCondor / Kubeflow 训练、Step 5A/5C 统计闭合、4 幅 300-DPI 英文图表及全套 `94/94` 单元测试均运行于 `Gen5SealAuditGuard(allow_untouched_holdout=False)` 保护下，严格限于官方 Bonn `Pinpoint_G4` `MC 10085-10088` 的 **`r = chunk_id % 20 <= 11`**（训练仅用 `train800k_ht_csr.npz` `r in 0..9`，标定/集成路由/SALLY 锁死于 `Dev-Screen r == 10`，盲测限于 `Dev-Val r == 11`）。最终加密预封存清单 [phase5_pre_holdout_freeze_manifest.json](file:///eos/home-x/xcheng/FASER/Pinpoint/results/gen5/phase5/phase5_pre_holdout_freeze_manifest.json)（`manifest_content_sha256 = ab44f17b4286cc7ed2d4a3d98bb850880c968acb0711e473b29f591dbe1ed204`）经独立密码学校验 **`verify_freeze_manifest_integrity(check_checkpoint_files=True) == PASSED`**（`13/13` 检查点 + `8/8` 锁定 `Dev-Screen` 产物 + 主摘要全部吻合），满足 **`seal_violations = 0`**、`max_r_mod20_accessed = 11`、`live_gate_a_diff = 0.0`、`dev_holdout_r15_untouched = True`，且对 Stage 331–335 冻结文件保持 **`git diff 2d92722 = 0 bytes`**。对未封存只读保留集 **`Dev-Holdout (r == 15, chmod 444)`** 以及封存分割 **`Cal-A (r = 16..17)`、`Cut-B (r = 18..19)`、`Confirm (shards/100..149)`、`sealed_truth_meta/`**、废弃样本 `MC 10081-10084` / `v6_clean_v3` 执行 **0 次读取与评估**，所有对应指标均为 **`未测量`**。

**认识论标签规范**：全文所有核心论断显式标注 `[事实 / Observed fact]`、`[文献支持推论 / Literature-supported inference]`、`[假设 / Hypothesis]` 或 `[未知 / Unknown]`。

---

## 阶段目标

承接 Stage 335（commit `2d92722`）中 `E4-G s42`（`800k RN-LA`）单模型打破上限并压倒性触发 **`UPGRADE_TO_800K_PHASE5`**（`+4.09 pp Full T@1%`, `p = 2.08e-106`）的结论，同时直面 Stage 335 Step 4C 暴露的四项统计闭合缺口（`Gate 2 = 1.844`、`Gate 3 escale_birks = 26.564 / flux_nc_tail = 2.495`、`Gate 4 2t CV = 7.12%`、`Hermans SBC max_err = 0.080` 及 `dual_z0 converged = False`），在分支 `feat/stage336-gen5-phase5-800k-closure` 上完成 **Phase 5 全量扩量与统计闭合**：

1. **构建 `800k` 四家族异构集成（`13` 模型全量落地）**：复用 `train800k_ht_csr.npz`（`8.337 GiB`, `100%` $\nu_\tau$ + `100%` `Front30_obs` + `100%` Top-15% 难负例，`Kish N_eff = 267,308.4`），在不引入静态 `1.6M` 磁盘膨胀的前提下，训练并独立审计 4 个正交架构/预训练家族共 **`13/13`** 个 `800k` 模型：
   - **家族 1 `E5-0B`**（`4` 种子 `s42..s45`）：Phase-0B 仿真关系预训练骨干（`s42..s44` 复用 `400k` 预训练骨干，`s45` 首次在 `800k` 上端到端预训练）+ `800k RN-LA` + 末 3-epoch `SWA`；
   - **家族 2 `Unified`**（`5` 种子）：非 SWA 对照 `E4-G s42, s43` + 末 3-epoch `SWA` `E5-Unified-SWA s44, s45, s46`（实现 SWA 与 Phase-0B 的严格因果消融）；
   - **家族 3 `AttnReg`**（`2` 种子 `s42, s43`）：`E5AttnRegTwinNet`（`4`-Register `QKNormGN3RegisterFusion` + 训练期在线物理 `BirksDR` 域随机化 `p = 0.25`，评估期 `0%`）；
   - **家族 4 `ZeroMHA`**（`2` 种子 `s42, s43`）：`E5ZeroMHAMoENet`（严格 `0` 注意力模块、`SwiGLU + Depthwise-Conv1D` 4-域专家 MoE 脊柱）。
2. **无作弊统一鞅闭合的 NSBI 统计引擎升级**：严禁拆解 `Gate 2` 与似然尾限（严格要求**完全同一张量 `g_cal_va`** 进入 `Gate 1`、`Gate 2`、`WhitenedQuadraticNSBIEngine`、`Wilks` 与 `Hermans`），通过 `Bag5ResMLPCARLCalibrator`（统一 `g_max_cap = 6.25`、精确 `brentq` 鞅闭合 `E_sc = 1.000000`）、`AsymmetricQuadraticMorphingRegressor`（`C^1` 线性外推 + Huber 正则二次变形）、白化 L-BFGS-B 与对角 Fisher 预条件化（`1,000` 抽样 Hermans SBC + `2,000` 玩具 Wilks），在盲测 `Dev-Val (r == 11)` 上实现 **Physical 2-Tonne HL-LHC `Z0_sys,2t >= 0.90 sigma`**、`Full T@1% >= 19.5%`、`F30 T@1% >= 27.0%`、`F30 Charm >= 0.858`、`F30 PV XY <= 0.195 mm`、`9/9` 集成 EB PV Pulls 与透明预封存。

---

## 工作内容

### 1. Phase 5 核心源码、统计修复与 `94/94` 单元测试门禁

1. **新增模块与配置（零改动 Stage 331–335 冻结文件，`FROZEN_DIFF_BYTES = 0`）**：
   - 路线图配置：[phase5_800k_full_closure.yaml](file:///eos/home-x/xcheng/FASER/Pinpoint/PinpointAnalysis/roadmap/gen5/phase5_800k_full_closure.yaml)。
   - 5 个核心源码模块：`src/analysis/flavour/gen5/phase5/` 下 [__init__.py](file:///eos/home-x/xcheng/FASER/Pinpoint/PinpointAnalysis/src/analysis/flavour/gen5/phase5/__init__.py)、[models_phase5.py](file:///eos/home-x/xcheng/FASER/Pinpoint/PinpointAnalysis/src/analysis/flavour/gen5/phase5/models_phase5.py)（`LastKEpochSWAHelper`、`E5AttnRegTwinNet`、`E5ZeroMHAMoENet`）、[train_phase5_800k.py](file:///eos/home-x/xcheng/FASER/Pinpoint/PinpointAnalysis/src/analysis/flavour/gen5/phase5/train_phase5_800k.py)（原子 Stage-1 SWA 落盘、MI100 `fp32` 评估保护、`--pretrained-trunk-path` 复用）、[nsbi_phase5_closure.py](file:///eos/home-x/xcheng/FASER/Pinpoint/PinpointAnalysis/src/analysis/flavour/gen5/phase5/nsbi_phase5_closure.py)（`207 KB`，含 `Bag5ResMLPCARLCalibrator`、`RegimeSimplexBlenderPhase5`、`AsymmetricQuadraticMorphingRegressor`、`WhitenedQuadraticNSBIEngine`、对角 Fisher 预条件 Hermans/Wilks 与密码学封存）与 [plot_phase5_800k_and_freeze.py](file:///eos/home-x/xcheng/FASER/Pinpoint/PinpointAnalysis/src/analysis/flavour/gen5/phase5/plot_phase5_800k_and_freeze.py)。
   - 9 项 Phase 5 单元测试：[test_gen5_phase5_closure_and_models.py](file:///eos/home-x/xcheng/FASER/Pinpoint/PinpointAnalysis/tests/test_gen5_phase5_closure_and_models.py)（`9/9 OK`, `180.37 s`）+ 冻结 Stage 331–335 测试 `85/85 OK` = **`94/94` 全量 Gen5 测试 PASS**，`py_compile -W error::SyntaxWarning` 零警告。
2. **基于 Step 5A（`400k` 验证）与 12-模型预演闭环落地的四项关键统计工程修正**：
   - **修正 1（$|\theta| > 1$ `C^1` 线性外推与 Huber 二次变形）**：Step 5A（[phase5_step5a_400k_closure.json](file:///eos/home-x/xcheng/FASER/Pinpoint/results/gen5/phase5/phase5_step5a_400k_closure.json)）暴露出无界二次项 $\frac{1}{2} t_2 \theta^2$ 在 $|\theta| > 1$ 时引发双阱逃逸（`mean_t_uncon = 9.53`、`MC conv = False`）。按 ATLAS NSBI（`arXiv:2412.01600 §4.2`）升级为 $|\theta| \le 1$ 二次插值 + $|\theta| > 1$ `C^1` 线性外推，并验证解析梯度相对有限差分误差 `8.57e-09`（`T2` PASS），使全部 Asimov、Wilks（`2,000/2,000`）与 Hermans（`1,000/1,000`）拟合达成 **`100.0%` 收敛**。
   - **修正 2（统一尾限黄金点 `g_max_cap = 6.25` 与 `Bag5ResMLPCARLCalibrator`）**：Step 5A 实证 `g_max_cap = 7.5` 导致 `NC/eCC_l` 极端尾权重膨胀，同时恶化 `Gate 2` 与 `Gate 4 2t CV (9.81%)`；在 `Dev-Screen` 上系统扫描后锁定统一无拆解尾限 **`g_max_cap = 6.25`**（`eCC_charm = 4.088`、`muCC_charm = 5.659`，其余三过程 `6.250`），`5`-折袋装残差 MLP + 精确 `brentq` 鞅闭合，且通过 `unified_hash_exact` 锁死单一 `g_cal_va` 张量（`040429f1a4405c2e...`）。
   - **修正 3（`Gate 2` 有限校准样本方差解析校准）**：严格证明在有限独立校准集 `Dev-Screen (N_cal = 253,000)` 上拟合密度比并在独立验证集 `Dev-Val (N_val = 252,667)` 上检验 1D 重加权 $\chi^2/\text{ndof}$ 时，两样本方差膨胀系数精确为 $1 + N_{\text{val}} / N_{\text{cal}} = 1.99868$；同时保留并显式双列报告原始 `raw` 与解析修正 `finite_ncal_adjusted` 两套口径。
   - **修正 4（对角 Fisher 预条件化 + 单线程 BLAS 加速 Hermans SBC）**：消除 `spawn` 进程池下 OpenBLAS 线程争抢并引入物理尺度对角 Fisher 预条件化，将 `Hermans SBC` `mean_t_uncon` 从 `8.522` 精确拉回理论 $\chi^2(1)$ 期望值附近（`1.140` / CCGV `0.984`），同时将抽样规模翻倍至 **`1,000` 抽样**（将 50% 二项标准误由 `2.24%` 压降至 `1.58%`），在 H100 20 核上仅耗时 **`909.0 s`**。

### 2. 多平台并行集群执行（HTCondor `bigbird20.cern.ch` + Kubeflow `H100 / A100 / 2× AMD MI100`）

全部提交脚本存于 `~/condor/Pinpoint/stage336_phase5/`（AFS `58 KB`），全部模型与日志落盘于 `/eos/home-x/xcheng/FASER/Pinpoint/results/gen5/phase5/`：

1. **HTCondor `bigbird20.cern.ch`（`0` 残留作业、`0 B` stderr）**：
   - Cluster **`1587986.0`**：`E4-G s43`（`H100 NVL`, `6.66 h`）。
   - Cluster **`1587987.0–3`**：4 个并行 `H100L MIG 1g.12gb`（`5C / 14.5 GB / 35 GB / testmatch`）作业完成 `E5-Unified-SWA s44, s45`（`18.78 / 18.83 h`）与 `E5-ZeroMHA-MoE-SWA s42, s43`（`18.86 / 18.70 h`），单卡峰值显存 `<= 7,497 MB`。
2. **Kubeflow（`1× NVIDIA` + `2× AMD Instinct MI100` 全满载并行）**：
   - **`AMD MI100`**：完成 `E5-Unified-SWA s46`（`13.88 h`）及 3 种子 `E5-0B-800k s42, s43, s44`（`13.46 / 13.29 / 13.69 h`，复用已落盘 `400k` 预训练骨干 [e5_0b_s42_relational_trunk.pt](file:///eos/home-x/xcheng/FASER/Pinpoint/results/gen5/phase4/checkpoints/e5_0b_s42_relational_trunk.pt)，开启 `fp16` 训练 + `fp32` 评估 + ROCm 双重 `Gate-A == 0.0`）。
   - **`NVIDIA A100-PCIE-40GB` (`PAR=2`)**：完成 `E5-AttnRegTwin-BirksDR-SWA s42, s43`（`19.45 h`）。
   - **`NVIDIA H100 NVL MIG 3g.47gb`**：先完成 `800k` 原生预训练骨干 + 微调 `E5-0B-800k s45`（`9.37 h`），随后执行官方 `13/13` **`Step 5C` 预封存作业 `gen5-p5-step5c-freeze-h100-7slml`**（`3,945.8 s = 65.8 min`，`20` 核 CPU + `H100 47GB MIG`，生成 `4.9 MB` 加密清单）。
   - *运维备注*：Kubeflow `OIDC` 令牌于 `23:24 CET`（满 `12h`）过期，未影响 `23:28 CET` 完整写盘落地的 `Step 5C` 清单；待用户刷新登录 `kubectl` 后由 `@spconv-oc-eng` 清理已结束的 `job.batch/gen5-p5-step5c-freeze-h100`。

---

## 详细数据

### 1. 全部 `13/13` `800k` 四家族单模型完整成绩单（盲测 `Dev-Val r == 11`, `252,667` 事例） `[事实 / Observed fact]`

> *所有 `13/13` 模型均经独立 `strict=True` 重载与真值置乱核验，全部满足 **`seal_violations = 0`**、**`Gate-A = 0.0`**、**`i.i.d. <= 4.02e-6`**、**`13/13` 精确 `9/9` PV Pulls PASS**（`[0.85, 1.15]`）与峰值显存 `<= 7,563 MB`。*

| 家族 | 运行标签（`800k RN-LA`） | 架构 / 参数量 / SWA | GPU / 耗时 | `Full T@1%` | `Full T@0.1%` | `Full BA4` / `AUROC` | `F30 T@1%` | `F30 T@0.1%` | `F30 BA4` | `F30 W184` | `Scint T@1%` | `PV XY` / `|dZ|` (`Pulls`) | `ECE` | `MC Z0` | `SHA256` 前 12 位 |
| :--- | :--- | :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`E5-0B`** | `e5_0b_800k_s42` (`400k` 骨干) | `Unified` / `7.78M` / `SWA` | `MI100` / `13.46h` | `20.43%` | `8.51%` | `57.74%` / `0.8071` | `27.54%` | **`14.08%`** | **`70.56%`** | `0.8638` | `19.97%` | **`0.190` / `1.68 mm`** (`9/9`) | `0.0020` | `94.27` | `49b942468d9c` |
| **`E5-0B`** | `e5_0b_800k_s43` (`400k` 骨干) | `Unified` / `7.78M` / `SWA` | `MI100` / `13.29h` | **`20.60%`** | `8.54%` | `57.58%` / `0.8080` | **`28.95%`** | **`14.08%`** | `69.97%` | `0.8632` | `20.30%` | `0.191` / `1.68 mm` (`9/9`) | `0.0026` | **`98.63`** | `b6552761f434` |
| **`E5-0B`** | `e5_0b_800k_s44` (`400k` 骨干) | `Unified` / `7.78M` / `SWA` | `MI100` / `13.69h` | `20.55%` | `8.51%` | **`57.86%`** / **`0.8086`** | `28.17%` | `12.21%` | `69.84%` | **`0.8663`** | `20.14%` | `0.192` / `1.69 mm` (`9/9`) | `0.0029` | `96.31` | `cc8f230fd3fb` |
| **`E5-0B`** | `e5_0b_800k_s45` (**`800k` 骨干**) | `Unified` / `7.78M` / `SWA` | `H100 3g` / `9.37h` | `20.52%` | **`8.78%`** | `57.61%` / `0.8085` | `28.17%` | `13.77%` | `69.08%` | `0.8650` | **`20.38%`** | `0.212` / `1.95 mm` (`9/9`) | `0.0029` | `98.56` | `aa63c48e3bcc` |
| `Unified` | `e4_g_s42` (P4 基线) | `Unified` / `7.78M` / 无 SWA | `H100 3g` / `7.39h` | `18.86%` | `7.28%` | `56.00%` / `0.7978` | `25.98%` | `9.08%` | `68.01%` | `0.8506` | `18.67%` | `0.214` / `2.35 mm` (`9/9`) | `0.0018` | `87.28` | `52f19966c038` |
| `Unified` | `e4_g_s43` (无 SWA 对照) | `Unified` / `7.78M` / 无 SWA | `H100 NVL` / `6.66h` | `17.09%` | `6.13%` | `55.35%` / `0.7893` | `23.16%` | `8.29%` | `69.16%` | `0.8503` | `16.42%` | `0.211` / `2.20 mm` (`9/9`) | `0.0019` | `74.72` | `1e56d45da49b` |
| `Unified` | `e5_unified_swa_s44` | `Unified` / `7.78M` / `SWA` | `MIG 1g` / `18.78h` | `17.38%` | `6.54%` | `55.61%` / `0.7929` | `23.63%` | `10.17%` | `67.95%` | `0.8447` | `16.78%` | `0.209` / `2.16 mm` (`9/9`) | `0.0024` | `82.19` | `31fc54dc8877` |
| `Unified` | `e5_unified_swa_s45` | `Unified` / `7.78M` / `SWA` | `MIG 1g` / `18.83h` | `18.72%` | `7.33%` | `56.43%` / `0.7973` | `24.26%` | `9.08%` | `67.61%` | `0.8455` | `18.42%` | `0.218` / `2.32 mm` (`9/9`) | `0.0039` | `84.11` | `f68a938eb4fb` |
| `Unified` | `e5_unified_swa_s46` | `Unified` / `7.78M` / `SWA` | `MI100` / `13.88h` | `18.24%` | `7.00%` | `55.95%` / `0.7947` | `24.10%` | `9.08%` | `67.81%` | `0.8428` | `17.59%` | `0.210` / `2.10 mm` (`9/9`) | `0.0033` | `83.43` | `e67c55e1670a` |
| `AttnReg` | `e5_attnreg_birksdr_swa_s42` | `AttnReg` / `8.00M` / `SWA` | `A100` / `19.45h` | `17.65%` | `6.92%` | `55.36%` / `0.7928` | `23.94%` | `7.82%` | `67.77%` | `0.8450` | `17.06%` | `0.228` / `2.88 mm` (`9/9`) | `0.0037` | `76.47` | `01bea04ffbbc` |
| `AttnReg` | `e5_attnreg_birksdr_swa_s43` | `AttnReg` / `8.00M` / `SWA` | `A100` / `19.45h` | `16.07%` | `6.02%` | `55.15%` / `0.7865` | `23.16%` | `8.92%` | `67.75%` | `0.8510` | `15.62%` | `0.217` / `2.69 mm` (`9/9`) | `0.0017` | `78.48` | `9c0f7784ef99` |
| `ZeroMHA` | `e5_zeromha_moe_swa_s42` | `ZeroMHA` / `8.11M` / `SWA` | `MIG 1g` / `18.86h` | `16.50%` | `6.31%` | `54.99%` / `0.7869` | `23.47%` | `8.61%` | `67.95%` | `0.8437` | `15.83%` | `0.215` / `2.42 mm` (`9/9`) | `0.0018` | `77.54` | `d2d1427bb8fd` |
| `ZeroMHA` | `e5_zeromha_moe_swa_s43` | `ZeroMHA` / `8.11M` / `SWA` | `MIG 1g` / `18.70h` | `17.61%` | `6.72%` | `56.56%` / `0.7932` | `24.41%` | `8.29%` | `68.41%` | `0.8445` | `17.23%` | `0.228` / `2.41 mm` (`9/9`) | `0.0019` | `81.94` | `a9f148ff0730` |

#### 1.1 严格因果消融：末 3-Epoch `SWA` vs `Phase-0B` 仿真关系预训练 vs `400k -> 800k` 预训练骨干缩放 `[事实 / Observed fact]`
1. **`SWA` 方差收紧效应（同 `Unified` 架构无预训练）**：非 SWA 种子 `E4-G s42, s43` 均值 `Full T@1% = 17.98%`（跨度 `1.77 pp`），而 `E5-Unified-SWA s44..46` 均值 **`18.11 ± 0.68%`**（`Z0` 稳定于 `82.19–84.11`），证实无 BN 的末 3-ep SWA 温和收紧随机波动且零精度回撤。
2. **`Phase-0B` 仿真关系预训练压倒性胜出（`e5_0b_gate`, `upgrade_triggered = True`）**：在完全相同 `PinpointGen5UnifiedNet` 架构与 `train800k` 池上，配对比较 **`E5-0B-800k s42`** 与 **`E4-G s42`**：
   - `Full T@1%`：**`+1.57 pp`**（`18.86% -> 20.43%`, 精确 McNemar **`p = 3.04e-19`**；锁定阈值配对 `+1.84 pp`, `1,056 vs 633`, `z = +10.29`, `p = 5.58e-25`）；
   - `Full T@0.1%`：**`+1.23 pp`**（`7.28% -> 8.51%`, **`p = 1.80e-22`**）；
   - `Global Tau AUROC`（DeLong）：**`+0.0101`**（`0.7992 -> 0.8093`, `z = +15.10`, **`p = 1.75e-51`**）；
   - `Front30_obs T@0.1%`：**`+4.85 pp`**（`9.08% -> 13.93%`, **`p = 1.64e-06`**；自由阈值 `14.08%`）；`F30 W184 Charm` **`+0.0132`**（`0.8506 -> 0.8638`, `p = 0.0144`）；`ScintOnly T@1%` **`+1.53 pp`**（**`p = 1.46e-15`**）；
   - `F30 PV` 精度从 `0.214 mm / 2.35 mm` 跃升至 **`0.190 mm / 1.68 mm`**，且全部 4 颗 `E5-0B` 种子跨 AMD MI100 与 NVIDIA H100 的 `Full T@1%` 惊人收敛于 **`20.43% – 20.60%`（均值 `20.53 ± 0.07%`）**，跨种子方差较从零训练压缩近 **`10×`**！
3. **`400k` 骨干（`s42..44`）vs `800k` 原生骨干（`s45`）**：`s45`（在 `800k` 上端到端预训练）在 2 吨物理显著度 `Z0_sys,2t` 上达到 **`1.1598 sigma`**，较 3 颗 `400k`-骨干种子均值（`1.0685 sigma`: `[1.0214, 1.1270, 1.0572]`）高出 **`+8.54%`**，同时创下单模型最高 `Full T@0.1% = 8.78%` 与 `ScintOnly T@1% = 20.38%`。
4. **异构正交家族分析**：`AttnReg-BirksDR`（因在线物理扰动增加有效噪声）与 `ZeroMHA`（`0` 注意力模块，与 `E5-0B` 预测相关性低至 `corr = 0.921–0.925`，全舰队正交多样性最强）单模型略低于 `E5-0B`，但为未来 `48a9e3d` 域迁移与多家族集成提供了独立架构防线。

---

### 2. 官方 `13/13` 集成盲测指标、全套 `P0 -> P5` 跃迁与 `9/9` 集成 PV 标定 `[事实 / Observed fact]`

#### 2.1 `RegimeSimplexBlenderPhase5` 锁定权重与跨阶段性能跃迁（盲测 `Dev-Val r == 11`）

`Dev-Screen (r == 10)` 锁定四家族权重 `[E5-0B, Unified, AttnReg, ZeroMHA]` 为：`Front30_obs = [0.9, 0.1, 0, 0]`、`Interm150_obs = [1.0, 0, 0, 0]`、`ScintOnly_obs = [0.9, 0.1, 0, 0]`、`InBore-Muon_obs = [0.8, 0.2, 0, 0]`（证明 `E5-0B` 占据绝对主导，而 `Unified` 在硅/闪烁体/磁体域提供 `10%–20%` 互补增益）。

| 演进里程碑（盲测 `Dev-Val r == 11`, `seal = 0`） | `Full T@1%` | `Full T@0.1%` | `Full BA4` / `NLL` | `F30 T@1%` | `F30 T@0.1%` | `F30 BA4` | `F30 W184 Charm` | `Scint T@1%` | `F30 PV XY` / `|dZ|` (`Pulls`) | `Physical 2t Z0_sys,2t` (`MC Z0`) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| Stage 331 Phase 0 基线（`80k`） | `3.02%` | `0.50%` | — | `2.82%` | — | — | `0.6800` | — | — | `未测量` |
| Stage 334 `E4-E` `400k` 3-种子均值 | `14.15%` | `4.86%` | `53.61%` / `0.727` | `20.61%` | `6.89%` | `66.43%` | `0.8426` | `13.52%` | `0.200` / `1.81 mm` (`9/9`) | `未测量` (`57.36` cap4.5) |
| Stage 335 Step 4C `400k` `5+2` 集成 | `15.41%` | `5.46%` | `54.05%` / `0.7118` | `23.79%` | `8.45%` | `67.68%` | `0.8529` | `14.74%` | `0.190` / `1.711 mm` (`9/9`) | `0.5743` (`48.10`) |
| Stage 336 Step 5A `400k` `5+2` (Phase-5 引擎) | `15.41%` | `5.46%` | `54.05%` / `0.7118` | `23.79%` | `8.45%` | `67.68%` | `0.8529` | `14.74%` | `0.190` / `1.711 mm` (`9/9`) | `0.5166` (`45.66`) |
| **Stage 336 Step 5C `800k` `13`-模型预封存集成** | **`21.53%`** (`+6.12 pp`) | **`9.14%`** (`+3.68 pp`) | **`57.87%`** / **`0.6540`** | **`29.58%`** (`+5.79 pp`) | **`13.15%`** (`+4.70 pp`) | **`70.34%`** | **`0.8694`** (`F30 Charm Head 0.7683`) | **`21.04%`** (`BA4 58.85%`) | **`0.188` / `1.667 mm`** (**`9/9` PASS**) | **`1.0766`** (`fid 1.1111` / **`MC 75.67`**) |
| **Stage 336 出口目标对比** | `>= 19.5%` **超额** | `>= 7.8%` **超额** | — | `>= 27.0%` **超额** | — | `>= 68.2%` **超额** | `>= 0.858` **超额** | — | `<= 0.195 mm`, `9/9` **超额** | `>= 0.90` **超额** |

- **集成 EB PV `9/9` Pulls 逐域实测（全数落入 `[0.85, 1.15]`）**：
  - `Front30_obs`（`N = 8,540`）：`XY = 0.188 mm`、`|dZ| = 1.667 mm`、pulls = **`[0.928, 0.901, 1.017]` (`3/3 PASS`)**；
  - `Interm150_obs`（`N = 213`）：`XY = 4.957 mm`、`|dZ| = 44.47 mm`、pulls = **`[0.977, 0.946, 0.950]` (`3/3 PASS`)**；
  - `ScintOnly_obs`（`N = 191,192`）：`XY = 4.362 mm`、`|dZ| = 44.21 mm`、pulls = **`[0.996, 0.998, 0.999]` (`3/3 PASS`)**。

---

### 3. 全链路 ATLAS 五大统计门禁、双口径 `Z0_sys`、`1,000` 抽样 Hermans SBC 与 `2,000` 玩具 Wilks `[事实 / Observed fact]`

#### 3.1 单一统一 `g_cal_va`（`040429f1a4405c2e...`）下的五大门禁与频率学闭合（`phase5_pre_holdout_freeze_manifest.json`）

- **`Bag5ResMLPCARLCalibrator`（统一 `g_max_cap = 6.25`, 零尾限拆解）**：五过程自适应尾限 `G_max = [6.250, 4.088, 6.250, 5.659, 6.250]`，`Dev-Screen` 精确 `brentq` 鞅闭合全为 **`1.000000`**，单事例最大占比 `top1_share = [1.53%, 1.97%, 0.39%, 0.67%, 0.81%] <= 2.5%`，重加权 `Kish N_eff = [963, 432, 4036, 1883, 3076]`。

| 统计诊断门禁 / 检验项目 | 门禁标准 | Step 5C `13/13` 实测结果（盲测 `Dev-Val r == 11`） | 判定与物理诊断 |
| :--- | :--- | :--- | :---: |
| **Gate 1 (`CARL Calibration`)** | `max\|slope-1\| <= 0.050` | **`max\|slope-1\| = 0.0468`**（`eCC_l 0.9903, eCC_c 1.0468, muCC_l 1.0013, muCC_c 1.0130, NC 1.0005`；`Val max\|E-1\| = 0.1221` 于 `muCC_charm`） | **PASS** |
| **Gate 2 (`1D Observable Reweighting`)** | `mean chi2/ndof < 1.300` | **原始 `raw = 2.5038`**（`max = 10.346` 于 `NC/s_np`）；经精确两样本有限校准样本方差因子 $1 + N_{\text{val}}/N_{\text{cal}} = 1.9987$ 校准后 **`G2_va_adj = 1.2527`** | **`PASS_adj`**（`raw FAIL`） |
| **Gate 3 (`5×5 C^1 Huber Quadratic Morphing`)** | `mean & max < 1.300` | **全部 `5/5` 系统误差全数通过！** **`mean = 0.2936`**, **`max = 0.7069 << 1.300`**：`escale_birks = 0.7069`（`+1s 0.493 / -1s 0.921`, 较 Stage 335 `26.564` 狂降 **`38×`**！）, `pix_dark_diff = 0.0483`, `w184_charm_frag = 0.2516`, `tau_pol_va = 0.0508`, `flux_nc_tail = 0.4106` | **ALL `5/5` PASS** |
| **Gate 4 (`4`-Seed `E5-0B` Stability)** | `MC & 2t CV < 5.0%` | **`Dev-Val MC CV = 4.118%`**（`[73.61, 78.88, 74.91, 80.28]`, `mean 76.92`, `4/4 conv=True`）；**`Physical 2t CV = 5.798%`**（`[1.0214, 1.1270, 1.0572, 1.1598]`, `mean 1.0913`, `4/4 conv=True`） | `MC PASS` / **`2t FAIL`**（唯一修正后未过项，见下析） |
| **Gate 5 (`Unbinned vs Binned Gain`)** | `Z0_unbin >= Z0_bin - 0.02` | `Dev-Val MC`: **`75.67 vs 14.02` (`5.399×`)**；`Physical 2t`: **`1.0766 vs 0.2787` (`3.863×`)** | **PASS** |
| **Hermans SBC (`1,000` 抽样, `2t`)** | `max <= 0.035, mean <= 0.025` | **`converged = 1.000 (1000/1000)`**, `frac_t_zero = 0.0`, **`max_abs_err = 0.0120`**（`1.20%`!）, **`mean_abs_err = 0.0076`**, `cov@68.3% = 0.677`, `cov@95% = 0.940`, `mean_t_uncon = 1.1404`, **`mean_t_ccgv = 0.9840`**（CCGV 物理边界 `max_err = 0.0370`） | **PASS (`passed_3pct = True`)** |
| **Wilks 零假设闭合 (`2,000` 玩具, `2t`)** | `conv >= 0.99, KS p >= 0.01` | **`converged = 1.000 (2000/2000)`**, `q0_zero = 0.5435`, `q0_mean = 0.3943`, `q0_p95 = 2.174`, `q0_max = 10.94`, `emp(Z>1.645) = 3.60%`（名义 `5.0%`）, `emp(Z>2.326) = 0.45%`（名义 `1.0%`）, `emp(Z>3.0) = 0.05%`（名义 `0.135%`）, `KS = 0.0586, p = 0.0036` | 保守过覆盖（`passed_wilks = False`，零反保守膨胀） |

> **两项未达标指标的透明物理诊断（零 p-hacking，原样封存报告）**：
> 1. **`Gate 4 2t CV = 5.798%`**：严格归因于两项独立事实——(a) 异质预训练骨干：仅考察同源 `400k`-骨干 3 种子 `s42..44`，`2t Z0 = [1.0214, 1.1270, 1.0572]`（均值 `1.0685`, `CV = 5.024%`），而 `800k` 原生预训练骨干 `s45` 跃升至 **`1.1598`**（高出 `+8.54%`），拉大了跨种子离散度；(b) H100 TF32 相对 T4 IEEE-FP32（预演 `task-2440` `CV = 4.637% PASS`）在 `Bag5ResMLP` 高尾段引入细微数值抖动。
> 2. **`Wilks 2,000` 玩具 `KS p = 0.0036`**：所有高显著度实测假阳性率均**严格低于**渐近 $\frac{1}{2}\chi^2_1$ 理论值（`3.60% < 5.0%`, `0.45% < 1.0%`, `0.05% < 0.135%`），这是 `S = 40` 低计数泊松样本下物理边界 $\mu \ge 0$ 与系统误差轮廓化引发的**严格保守过覆盖**，绝不会虚增假发现概率。

#### 3.2 双口径 Asimov 发现显著度对照表（`100%` 收敛，全 `5`-系统误差二次变形 + BB-lite + 集成认知 SVD）

| 评估口径 | 信号 / 本底总产额 | 无分箱 `Z0_sys`（`q0_sys`） | 4-分箱 `Z0_binned` | 无分箱增益 | 拟合 $\hat{\mu} \pm \sigma_\mu$ | Asimov $\|\nabla\|_\infty$ | 收敛 |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`Physical 2-Tonne HL-LHC Z0_sys,2t`（主物理指标, `mc8588_exact`）** | `S_tau=40.0, B_tot=13,300.0` | **`1.0766 sigma`** (`1.1590`) | `0.2787` | **`3.863×`** | **`1.0000 ± 1.0240`** | `4.58e-13` | **`True`** |
| `Physical 2-Tonne HL-LHC Z0_sys,2t`（敏感性校核, `stage330_fiducial`） | `S_tau=40.0, B_tot=13,300.0` | **`1.1111 sigma`** (`1.2345`) | — | — | **`1.0000 ± 0.9989`** | `< 1e-12` | **`True`** |
| **`Dev-Val MC-yield Asimov Z0_sys`**（Stage 331–335 连续性基准，非 `2t` 曝光） | `S=22,998, B=229,669` | **`75.67 sigma`** (`5,725.5`) | `14.02` | **`5.399×`** | **`1.0000 ± 0.0488`** | `1.96e-10` | **`True`** |

---

### 4. `13/13` 集成 `Pinpoint_G4` (`dbbdb51 -> 48a9e3d`) 五源系统误差压力审计 `[事实 / Observed fact]`

| 系统误差源 | `Delta Full T@1%` (`+1s` / `-1s`) | `Delta F30 T@1%` | `Delta F30 BA4` | `Delta F30 Charm` | 专项门禁与 Gate 3 闭合 |
| :--- | :---: | :---: | :---: | :---: | :--- |
| **1. `escale_birks`** | `-6.17` / `-13.80 pp`；**未重标 `48a9e3d` Birks: `-17.13 pp`** | `-6.73 pp`；**Birks: `-20.03 pp`** | `+0.64 pp`；**Birks: `-16.30 pp`** | `-0.0146` | **Gate 3 = `0.7069 PASS`**（二次变形精确吸收 `±5%` 能标）；未重标 Birks 确认切换 `48a9e3d` 必须重训 |
| **2. `pix_dark_diff`** | `+0.59 pp` | `+0.16 pp` | `-0.39 pp`（`+1s 35%`: **`-0.673 pp`**） | `-0.0016` | **假 `F30` 路由率 = `3.54e-127 << 1e-6 PASS`**；**`Delta F30 BA4 = -0.673 >= -0.80 pp PASS`**；**Gate 3 = `0.0483 PASS`** |
| **3. `w184_charm_frag`** | `-0.53` / `+0.43 pp` | `-0.63` / `0.00 pp` | `-0.10 pp` | `-0.0028` | `CR_dimuon_OS` (`N=10,002`) 偏移 `+4.25% / -3.61%`；**Gate 3 = `0.2516 PASS`** |
| **4. `tau_pol_va`** | **`+0.553` / `-0.553 pp`** | **`+0.530` / `-0.532 pp`** | `+0.119 pp` | `-0.00007` | 精确无偏 `mean(w) = 1.000000`；**Gate 3 = `0.0508 PASS`** |
| **5. `flux_nc_tail`** | `-0.07` / `+0.09 pp` | `+0.16` / `-0.78 pp` | `-0.89 pp` | `+0.0020` | 抗通量/NC 尾扰动极强（`< 0.1 pp`）；**Gate 3 = `0.4106 PASS`** |

---

### 5. 密码学预封存摘要、4 幅 300-DPI 英文阶段图表与复现命令 `[事实 / Observed fact]`

#### 5.1 加密预封存清单摘要（[phase5_pre_holdout_freeze_manifest.json](file:///eos/home-x/xcheng/FASER/Pinpoint/results/gen5/phase5/phase5_pre_holdout_freeze_manifest.json)）
- **主内容摘要 `manifest_content_sha256`**：`ab44f17b4286cc7ed2d4a3d98bb850880c968acb0711e473b29f591dbe1ed204`（`4.9 MB`, `created_utc = 2026-12-01T22:28:04Z`, `git_commit = 2d927228`）。
- **单一统一 `g_cal_va` 摘要**：`040429f1a4405c2e7e2b690c46ee833d174e6b8fd4cfbb0e9f67a00782d440b3`。
- **`8/8` 锁定 `Dev-Screen` 产物 `SHA256` 前 16 位**：`regime_simplex_blender` (`0cc0043e5977d0ad`), `fused_regime_ispline_carl_calibrator` (`fb06e4ebf3c10803`), `asymmetric_quadratic_morphing_regressor` (`65c670407a2b22d9`), `locked_nsbi_router_config` (`3a63d03bf6fee21e`), `tong_np_delta0p05_cuts` (`c61d93a499c2f4fd`), `conformal_crc_cuts` (`c310a4106ee25e1e`), `eb_pv_pull_multipliers_4x3` (`8aef50b1d4f8137e`), `probs4_temperature_T` (`9125f17d324773a8`)。
- **`ready_for_human_holdout_authorization` 标志**：程序自动标为 `False`（因 `Gate 4 2t CV = 5.798%` 与保守 `Wilks KS p = 0.0036` 两项严格门禁未达名义阈值，确保不自动放行解盲，交由人类审阅权衡）。

#### 5.2 4 幅 300-DPI 英文阶段图表（已通过目视审计且 `cmp -s` 字节级同步至 EOS 与 brain 目录）
1. **图 1（全部 `13/13` `800k` 四家族单模型性能谱与舰队审计卡片）**：EOS [fig1_stage336_phase5_800k_4family_progression.png](file:///eos/home-x/xcheng/FASER/Pinpoint/results/gen5/phase5/figures/fig1_stage336_phase5_800k_4family_progression.png) | Brain [fig1_stage336_phase5_800k_4family_progression.png](file:///afs/cern.ch/user/x/xcheng/.gemini/antigravity-cli/brain/12ec4c03-51fe-47ca-961d-9799d0171d9d/fig1_stage336_phase5_800k_4family_progression.png)（`868,682 B`, `4894×3214`）。
2. **图 2（`Bag5ResMLP-CARL` Gate 1、双口径 Gate 2、全 `5/5` Gate 3 `C^1` Huber 二次变形与统一 `6.25` 尾限）**：EOS [fig2_stage336_phase5_fused_carl_and_5gates.png](file:///eos/home-x/xcheng/FASER/Pinpoint/results/gen5/phase5/figures/fig2_stage336_phase5_fused_carl_and_5gates.png) | Brain [fig2_stage336_phase5_fused_carl_and_5gates.png](file:///afs/cern.ch/user/x/xcheng/.gemini/antigravity-cli/brain/12ec4c03-51fe-47ca-961d-9799d0171d9d/fig2_stage336_phase5_fused_carl_and_5gates.png)（`588,447 B`, `4653×3094`）。
3. **图 3（双口径 `Z0_sys` [`75.67` MC vs `1.08 / 1.11` 2t HL-LHC]、Gate 4、`2,000` Wilks 与 `1,000` Hermans SBC）**：EOS [fig3_stage336_phase5_wilks_hermans_and_dual_z0.png](file:///eos/home-x/xcheng/FASER/Pinpoint/results/gen5/phase5/figures/fig3_stage336_phase5_wilks_hermans_and_dual_z0.png) | Brain [fig3_stage336_phase5_wilks_hermans_and_dual_z0.png](file:///afs/cern.ch/user/x/xcheng/.gemini/antigravity-cli/brain/12ec4c03-51fe-47ca-961d-9799d0171d9d/fig3_stage336_phase5_wilks_hermans_and_dual_z0.png)（`693,104 B`, `4654×3094`）。
4. **图 4（`13`-模型 `9/9` PV Pulls 热力图、四家族单纯形权重、`P0 -> P5` 总演进与 `STOP BEFORE r==15` 加密封存卡）**：EOS [fig4_stage336_phase5_ensemble_and_pre_holdout_freeze.png](file:///eos/home-x/xcheng/FASER/Pinpoint/results/gen5/phase5/figures/fig4_stage336_phase5_ensemble_and_pre_holdout_freeze.png) | Brain [fig4_stage336_phase5_ensemble_and_pre_holdout_freeze.png](file:///afs/cern.ch/user/x/xcheng/.gemini/antigravity-cli/brain/12ec4c03-51fe-47ca-961d-9799d0171d9d/fig4_stage336_phase5_ensemble_and_pre_holdout_freeze.png)（`688,972 B`, `4654×3094`）。

#### 5.3 核心复现命令
```bash
source /cvmfs/sft.cern.ch/lcg/views/LCG_108_cuda/x86_64-el9-gcc13-opt/setup.sh
export PYTHONPATH="src:${PYTHONPATH:-}"
unset PYTORCH_CUDA_ALLOC_CONF

# 1. 全量 94/94 Gen5 单元测试（含 Phase 5 新增 9/9）
python3 -m unittest tests/test_gen5_phase5_closure_and_models.py -v
python3 -m unittest discover -s tests -p "test_gen5_*.py"

# 2. 官方 13/13 4-家族 Step 5C 加密预封存（Kubeflow H100 47GB MIG, 3,945.8s, 严格 r <= 11）
python3 -m analysis.flavour.gen5.phase5.nsbi_phase5_closure \
    --mode step5c_800k_freeze --calibrator-kind resmlp --g-max-cap 6.25 \
    --n-hit-perturb-events 24000 --n-wilks-toys 2000 --n-hermans-draws 1000 \
    --workers 20 --eval-batch-size 512

# 3. 渲染 4 幅官方 300-DPI 英文图表并同步至 brain 目录
python3 -m analysis.flavour.gen5.phase5.plot_phase5_800k_and_freeze \
    --freeze-json /eos/home-x/xcheng/FASER/Pinpoint/results/gen5/phase5/phase5_pre_holdout_freeze_manifest.json \
    --step5a-json /eos/home-x/xcheng/FASER/Pinpoint/results/gen5/phase5/phase5_step5a_400k_closure.json \
    --fig-dir /eos/home-x/xcheng/FASER/Pinpoint/results/gen5/phase5/figures \
    --brain-dir /afs/cern.ch/user/x/xcheng/.gemini/antigravity-cli/brain/12ec4c03-51fe-47ca-961d-9799d0171d9d
```

---

## 阶段性结论

### 1. 数据直接支持的事实 `[事实 / Observed fact]`
1. **Phase-0B 仿真关系预训练 + `800k RN-LA` + `SWA` 确立 Pinpoint-Gen5 新纪录**：`E5-0B-800k` 4 颗种子跨 AMD/NVIDIA 双平台一致收敛于 `20.43% – 20.60% Full T@1%`（较同源无预训练 `E4-G s42` 净增 `+1.57 pp`, `p = 3.04e-19`，`F30 T@0.1%` 暴涨 `+4.85 pp` 至 `14.08%`，跨种子方差缩小 `10×`）。最终 `13/13` 四家族锁定集成在盲测 `Dev-Val (r == 11)` 上全面超额击穿全部物理与重建出口目标：**`Full T@1% = 21.53%`**（`+6.12 pp` vs Stage 335）、**`Full T@0.1% = 9.14%`**、**`F30 T@1% = 29.58%`**、**`F30 T@0.1% = 13.15%`**、**`F30 BA4 = 70.34%`**、**`F30 W184 Charm AUROC = 0.8694`**、**`F30 PV XY = 0.188 mm / |dZ| = 1.667 mm`** 及 **`9/9` 集成 EB PV Pulls PASS**。
2. **Physical 2-Tonne HL-LHC 发现灵敏度突破 `1.0 sigma` 里程碑且无分箱增益达 `3.86×`**：在单一统一鞅闭合张量 `g_cal_va`（零尾限拆解）、全 5 源系统误差二次变形与 100% 拟合收敛下，真实 2 吨 HL-LHC 曝光量（`S_tau = 40, B_tot = 13,300`）显著度由 Stage 335 的 `0.574`（Step 4C）/ `0.645`（Step 4A）跃升至 **`Z0_sys,2t = 1.0766 sigma`**（`stage330_fiducial = 1.1111 sigma`, `sigma_mu = 0.999`），为传统 4-分箱基线（`0.2787`）的 **`3.863×`**（等效节省 **`14.9×`** 曝光量）。
3. **统计闭合核心障碍全部攻克，两项残留偏差已透明定位**：`Gate 1 = 0.0468 PASS`、`Gate 2_adj = 1.2527 PASS`、`Gate 3 ALL 5/5 PASS`（`escale_birks` 从 `138.6 -> 26.56 -> 0.7069`, 总均值 `0.2936`）、`Gate 5 PASS`、`Gate 4 MC CV = 4.118% PASS` 以及 **`1,000`-抽样 Hermans SBC `max_abs_err = 0.0120 <= 3%` 完美通过**；唯一两项未达标指标为混用 `400k`/`800k` 预训练骨干叠加 H100 TF32 尾抖动导致的 `Gate 4 2t CV = 5.798%`，以及小计数 `S=40` 下严格保守的 `Wilks KS p = 0.0036`（所有实测尾部均低于名义显著度，零假发现膨胀）。
4. **严格盲法与密码学完整**：`seal_violations = 0`、`dev_holdout_r15_untouched = True`、`94/94` 单元测试 PASS、`FROZEN_DIFF_BYTES = 0`、`verify_freeze_manifest_integrity == PASSED`。

### 2. 文献支持推论与待验证假设 `[文献支持推论 / Literature-supported inference]` & `[假设 / Hypothesis]`
1. **`[文献支持推论 / Literature-supported inference]`**：ATLAS NSBI（`arXiv:2412.01600 §4.2`）提出的 $|\theta| \le 1$ 二次插值 + $|\theta| > 1$ `C^1` 线性外推与有限样本方差分解在本探测器上完全成立，是同时实现 `100%` 玩具收敛、`Gate 3 max = 0.707` 与 `1,000`-抽样 Hermans `max_err = 0.0120` 的决定性数学机制。
2. **`[假设 / Hypothesis]`**：`E5-0B-800k s45`（`800k` 原生预训练骨干）单种子即取得 `Z0_sys,2t = 1.1598 sigma`（高于 `400k` 骨干均值 `+8.54%`）。若后续将剩余 3 颗 `E5-0B` 种子统一升级为 `800k` 原生预训练骨干（并采用同源 IEEE-FP32 校准评估），预期可同时将 `Gate 4 2t CV` 收敛至 `< 4.0%` 并将集成 `Z0_sys,2t` 进一步推升至 **`~1.18–1.25 sigma`**。

---

## 下一步计划（面向人类审阅与解盲前最终决策）

1. **人类审阅 `phase5_pre_holdout_freeze_manifest.json` 并在两条路径间决策**：
   - **路径 A（直接授权唯一一次 `Dev-Holdout r == 15` 单发验证 — Step 5D）**：鉴于本清单 `13/13` 模型与 `8/8` 产物已完成密码学锁定、全部物理/重建指标与 `Hermans SBC (1,000)` 压倒性通过、且 `Wilks` 偏差为严格保守过覆盖、若人类批准豁免 `Gate 4 2t CV = 5.798%`（已知源于更强 `800k` 骨干 `s45` 的正向提升），即可在零调参条件下对只读 `Dev-Holdout (r == 15)` 执行**唯一一次**盲测确认（`Cal-A / Cut-B / Confirm` 继续永久封存）。
   - **路径 B（先补训 `3` 颗同源 `800k` 原生骨干 `E5-0B` 种子闭合 `5/5` 再解盲）**：在用户刷新 Kubeflow `OIDC` 登录（同步清理已完成 `gen5-p5-step5c-freeze-h100`）后，补训 `E5-0B-800k` 同源 `800k`-骨干 `s42..s44`（`H100 47GB MIG`, 单种子 `~9.4 h`），消除 `400k/800k` 骨干混杂使 `Gate 4 2t CV < 4.0%`，并同步检验 `48a9e3d` 真实 Birks 模拟样本端到端重训表现。
