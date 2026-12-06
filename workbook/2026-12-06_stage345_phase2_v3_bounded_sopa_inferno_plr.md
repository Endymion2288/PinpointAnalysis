# Stage 345: Phase-2 v3 Bounded-Score SOPA-S 与 Logit-L2 锚定修复（`pilot_d2_hydralora_inferno`）

## 阶段目标

针对 Stage 344 Wave 4 v2（HTCondor Cluster `1590700.1`，`pilot_d2_hydralora_inferno_s43`，`r00:r01:r02` `N=765,000`）在全量 12 epoch 训练后虽解锁大幅 INFERNO-v2 噪声正交化收益、却因 Epoch 1 `T@1%` 骤降且 `best_r10_epoch=null` 触发 `ExitCode=3` 的根因，完成以下目标：

1. 保留 INFERNO-v2 已证实的真实非线性端到端（E2E）Asimov Profile Likelihood Ratio（PLR）增益，彻底消除无界 logit 上 `HTSOPAPAUCLoss` 的方差压缩漏洞与 `logaddexp` EMA 冻结效应。
2. 在零修改 Stage-1 冻结主干（`src/analysis/flavour/gen5/`、`unified_gen6.py`、`tail_hydralora.py` 及全部 14 份 YAML `config_sha256` 保持比特级不变）的前提下，实现并验证 Phase-2 v3 修复。
3. 在双 PyTorch 环境（`2.7.1` / `2.3.1`）、真实 `p0_clean_8m_s43` 匹配步数 `r00 -> r10` 闭环及真实非线性 E2E `DifferentiablePinpointDigitizer(±1σ)` Asimov PLR 上全部达标，通过独立 Line-1-to-EOF 审计后原子落地并准备 Wave 4 v3 重新提交。

---

## 工作内容

### 1. Wave 4 v2 (`1590700.1`, `s43`) 故障根因诊断与物理验证

- 对 `pilot_d2_hydralora_inferno_s43_1590700.out`、`phase2_summary.json` 及未见 `r10` 切片（`N=3,036`，12 次前向含真实非线性端到端 `DifferentiablePinpointDigitizer(±1σ)`）执行只读法医分析（`#475`）：
  - **正面物理突破**：v2 的 `Z0_prof` 跃升并非方差塌缩或线性切空间利用（纯缩放对照 `0.393 * s_tau` 得 `ΔZ0_prof = 0.0000`）。在未见 `r10` 上，真实非线性硬分箱 8-bin Asimov PLR `z0_plr_prof` 由 `0.3683` 增至 **`0.4438`（`+0.0754`, `+20.5%`）**，软 E2E `Z0_prof` 由 `0.2128` 增至 **`0.3447`（`+0.1319`, `+62.0%`）**；`birks` 信号-系统误差 Fisher 共线性 `I_{0,birks}` 压缩 **`27×`**（`-1.441 -> -0.053` 软 / `-2.661 -> -0.723` 硬），`I_{0,escale}` 压缩 **`17×`**（`+0.930 -> +0.055` 软 / `+1.850 -> +0.600` 硬），`det-only Z0` 升至 `0.5149`（达到统计上限 `0.5184` 的 `99.3%`），且 `r10` `T@0.1%` 上升 `+0.0012`（`0.0474 -> 0.0486`）。
  - **退化根因（目标函数冲突 + 步数放大 `29×`）**：
    1. 无界 logit 上的 `HTSOPAPAUCLoss` 存在尺度压缩漏洞：当 `s = c * s_tau` 从 `c=1.0` 压缩至 `c=0.2` 时，v2 总目标 `0.25*sopa + 1.0*kl` 从 `2.0980` 骤降至 `0.4473`，且 Step-0 梯度中无界 SOPA 占比高达 `99.4%`；同时 `logaddexp` 线性域 EMA 导致权重冻结于 `r_i = 0.0183`。
    2. Bernoulli KL 锚定在高置信负 logit 区域与高 logit 尾部曲率仅为 `p(1-p) ~ 0.01`（相比均匀 logit 二次惩罚弱约 `444×`），无法约束 `stdr` 塌缩至 `0.408/0.434` 及 `tsat` 升至 `28.22%`。
    3. 全量 3 shard（`N=765,000`, `bs=2048`）使总步数由 T4 验证时的 `156` 步放大 `29×` 至 `4,488` 步，首次 `r10` 评估推迟至 `step=374`（Ep 1 结束时 `T@1%` 已下跌 `-0.0470`）。
- 执行止损与归档：`condor_rm -name bigbird20.cern.ch 1590700` 移除尚未结束的 `.0`/`.2`，并将 `checkpoints/pilot_d2_hydralora_inferno_s4{2,3,4}` 完整归档至 `/eos/home-x/xcheng/FASER/Pinpoint/results/gen6/diag_stage345_wave4_v2_sopa_archive/checkpoints/`。

### 2. Stage 345 Phase-2 v3 四文件代码与配置修改

遵循 Zhu et al. (ICML 2022, `arXiv:2203.00176`) 对 SOPA-S 有界预测分数 `[0,1]` 的理论前提与 De Castro & Dorigo (`arXiv:1806.04743`) INFERNO Fisher 正交化框架，在零修改 Stage-1 主干与 `tail_hydralora.py` 的前提下仅修改 4 个文件：

1. **`src/analysis/flavour/gen6/losses_and_opt.py`**：
   - `HTSOPAPAUCLoss` 新增可选参数 `bounded_score_mode: bool = False`（保持旧接口向后兼容）：开启后将分数映射至有界区间 `p = sigmoid((s - (-0.3)) / 1.5)`，并采用有界空间默认 `margin=0.25`、`band_lambdas=(0.04, 0.12)`。
   - 支持 `gamma_s = 1.0` 批内直算模式（`batch_direct=True`，`r_i == 1.0`），彻底消除 `logaddexp` EMA 滞后与冻结（在 `bs=2048` 下每 batch 已含约 `1,860` 个负样本）。
2. **`src/analysis/flavour/gen6/train_phase2_tail.py`**：
   - 新增 `anchor_mode="logit_l2"`（保留默认 `"bernoulli_kl"` 兼容）：计算 `mean(dp^2) + 1.5 * mean_tail(dp^2)`（`tail_mask = (s_base >= -0.30)`），在 bulk 与高纯度尾部提供均匀 `O(1)` 曲率，防止 `stdr` 塌缩与 `tsat` 膨胀。
   - 新增 `--eval-every-steps`（YAML 默认 `100`）Epoch 内高频 `r10` 验证：严格基于全量训练缓存计算 FP64 `warm_start_fisher`（消除 mini-batch Jensen 偏差，且零 `r10` 信息泄漏入 `i_bar_fp64`），并在峰值健康步原子保存 `phase2_hydralora_best_r10.pt`。
   - 更新物理健康门槛：`sat < 2%`、`tsat < 5%`、`stdr_all, stdr_bulk ∈ [0.75, 1.30]`、`dp_std >= 0.03`、`dT1% >= -0.0015`、`dT01% >= -0.0010`、`dCharm >= -0.0020`，移除不合理的 `dContam >= -0.005` 惩罚（降低 charm 污染在 `Tau_vs_W184_Charm` 稳定时为物理正收益）；选择得分 `sel = dT1% + 2*dT01% + 0.10*dZ0_prof`。
   - 修复 Step-0 warmup 调度顺序（`scheduler.step` 先于 `optimizer.step`），并新增非 smoke 模式下 `--val-shards` 必须满足 `r_mod20 == 10`（同时检查 `manifest.json` 与 `r_mod20.npy`）的硬性防泄漏校验。
3. **`roadmap/gen6/configs/pilot_d2_hydralora_inferno.yaml`**：
   - 切换至 Stage 345 v3 调优参数：`epochs: 4`、`eval_every_steps: 100`、`lr: 1.5e-4`、`sopa_bounded_score_mode: true`、`sopa_gamma_s: 1.0`、`sopa_margin: 0.25`、`sopa_band_lambdas: [0.04, 0.12]`、`anchor_mode: logit_l2`、`lambda_sopa: 3.00`、`lambda_inferno: 0.60`、`lambda_mart: 0.10`、`lambda_anchor: 0.35`。
   - 验证全部 14 份 YAML 的 `config_sha256` 比特级不变（`pilot_d2_hydralora_inferno.yaml = 3008af867b16acca`）。
4. **`tests/test_gen6_trainers.py`**：
   - 新增 3 项 Stage 345 回归测试（有界 SOPA 反压缩 + `gamma_s=1.0` 零冻结、`logit_l2` bulk/tail 二阶曲率对比 Bernoulli KL、Epoch 内 `eval_every_steps` 保存 `best_r10.pt` + 移除 `dContam` 惩罚 + 拒绝 `r11` 作为 `--val-shards`）。

### 3. 零漂移窗口原子落地与 Wave 4 v3 Condor 配置更新

- 先完成补丁导出与只读 `git apply --check`、本阶段报告编写及签名刷新脚本准备，再通过单条链式命令在 `<2s` 内原子执行 `git apply && git add && git commit && refresh_signoff`，避免任何在途 HTCondor/Kubeflow 作业触发 `Gate0BlockerError`。
- 仅更新 `/afs/cern.ch/user/x/xcheng/condor/Pinpoint/gen6_g6_0_pilots/submit_wave4_post_stage1_d2_tail.sub` 中 `s42/s43/s44` 的 `EPOCHS: 12 -> 4` 及头部注释（已审计通过的 `run_phase2_tail_pilot.sh` 保持不变，自动继承 YAML `eval_every_steps: 100`），等待独立审计通过后再提交。

---

## 详细数据

### 1. Wave 4 v2 (`1590700.1`, `s43`) 关键对比数据（实测，未见 `r10`）

- 全量 `r10`（`N=253,000`）：`ep=0 -> ep=12`：`T@1%` `0.1490 -> 0.1338 (-0.0152)`，`T@0.1%` `0.0474 -> 0.0486 (+0.0012)`，`F30_T@1%` `0.1730 -> 0.1631 (-0.0100)`，`Tau_vs_W184_Charm` `0.7281 -> 0.6934 (-0.0347)`，`stdr` `1.000/1.000 -> 0.408/0.434`，`tsat` `0.00% -> 28.22%`，`Z0_prof` `0.2686 -> 0.4217 (+0.1532)`。
- 未见 `r10` 非线性 E2E 验证切片（`N=3,036`，真实 `DifferentiablePinpointDigitizer(±1σ)`）：
  - 8-bin 硬分箱 Asimov PLR `z0_plr_prof`：`0.3683 -> 0.4438 (+0.0754, +20.5%)`；`z0_plr_stat`：`0.7050 -> 0.6447 (-0.0603)`。
  - 软 E2E `Z0_prof`：`0.2128 -> 0.3447 (+0.1319, +62.0%)`；纯缩放对照 `0.393 * s_tau`：`0.2128 -> 0.2128 (Δ=0.0000)`。
  - 噪声共线性：`I_{0,birks}` `-1.441 -> -0.053`（软）/ `-2.661 -> -0.723`（硬）；`I_{0,escale}` `+0.930 -> +0.055`（软）/ `+1.850 -> +0.600`（硬）；`det-only Z0` `0.4132 -> 0.5149`（统计上限 `0.5184` 之 `99.3%`）。

### 2. Stage 345 v3 Step-0 尺度反压缩数学验证（`p0_clean_8m_s43` 实测 `r00`, `B=2048`）

| 缩放因子 `c` (`s = c * s_tau`) | `v3_sopa` | `v3_anchor` | `3.0*sopa + 0.35*anc` | `v3_tot (无 inf)` | 旧 `v2 (0.25*sopa + 1.0*kl)` |
|---:|---:|---:|---:|---:|---:|
| **1.0** | 0.1639 | 0.0000 | **0.4916** | **0.4938** | 2.0980 |
| 0.8 | 0.1082 | 0.5162 | 0.5054 | 0.5180 | 1.5123 |
| 0.6 | 0.0663 | 2.0647 | 0.9214 | 1.0524 | 0.9829 |
| 0.4 | 0.0484 | 4.6456 | 1.7711 | 2.4570 | 0.5829 |
| 0.2 | 0.0485 | 8.2588 | 3.0362 | 6.0867 | 0.4473 |

- **Step-0 四损失梯度归因**：
  - `3.00*SOPA_bounded`：`||ds|| = 0.2398`，`slope_d = -0.000291`，`tail_d = -0.008166`（`pos = +0.000097`, `neg = -0.024692`）。
  - `0.60*INFERNO-v2`：`||ds|| = 0.3009`，`||ddg|| = 0.7331`，`slope_d = -0.000103`，`tail_d = +0.006119`（`pos = +0.016702`, `neg = -0.015047`）。
  - `0.10*Mart`：`||ds|| = 0.0040`；`0.35*Anchor`：`||ds|| = 0.0000`。
  - 合成总梯度：`||ds|| = 0.3783`，`tail_pos_d = +0.016798`（推升尾部 tau），`tail_neg_d = -0.039693`（压低尾部硬本底），SOPA 与 INFERNO 梯度达到 `~1:1` 平衡（替代旧 v2 的 `99.4%` 无界 SOPA 垄断）。

### 3. Stage 345 v3 真实 `p0_clean_8m_s43` 匹配步数闭环与 E2E Asimov PLR（T4 实测）

- 样本与设置：`r00` stride-3（`N=85,000`）训练 `504` 步（`epochs=12`, `eval_every_steps=50`），评估于未见 `r10`（`N=63,250`）与真实非线性 E2E 切片（`N=3,036`）；产物 `/tmp/stage345_verify/{verify_summary.json,phase2_hydralora_best_r10.pt}`。
- 选中检查点：`best_r10_step = 100`（`best_r10_epoch = 3`，`sel = +0.0042`，`is_healthy = True`）：
  - **分布健康度（全项通过）**：`sat = 0.00%`（`<1%`）、`tsat = 0.00%`（`<3%`）、`stdr_all = 0.979`、`stdr_bulk = 0.981`（`∈ [0.80, 1.20]`）、`dp_std = 0.079`（`∈ [0.05, 0.50]`）。即便训练至终点 `step=504`，仍有 `sat = 0.00%`、`tsat = 0.00%`、`stdr = 0.959/0.990`、`dp_std = 0.500`、`train Z0_prof = 0.3658 (+0.1018)`，全程零饱和零塌缩。
  - **`r10`（`N=63,250`）判别指标（全项通过）**：
    - `T@1%`：`0.1501 -> 0.1515`（**`Δ = +0.0014`**，门槛 `>= 0.0000`）
    - `T@0.1%`：`0.0499 -> 0.0508`（**`Δ = +0.0009`**，门槛 `>= +0.0005`）
    - `Tau_vs_W184_Charm`：`0.7264 -> 0.7260`（**`Δ = -0.0004`**，门槛 `>= -0.0015`）
    - `Charm_vs_Light_Contam`：`0.5491 -> 0.5485`（`Δ = -0.0006`）
  - **真实非线性 E2E `DifferentiablePinpointDigitizer(±1σ)` Asimov PLR（未见 `r10` `N=3,036`，全项通过）**：
    - 硬分箱非线性 Asimov PLR `z0_plr_prof`：`0.6515 -> 0.7052`（**`Δ = +0.0537`, `+8.24%`**，L-BFGS-B `success=True`）
    - 线性形变 PLR `z0_plr_prof_lin`：`0.6320 -> 0.6661`（`+0.0341`, `+5.39%`）
    - 硬分箱 Fisher `z0_hard_fisher_prof`：`0.6182 -> 0.6496`（`+0.0314`, `+5.08%`）
    - 纯统计 `z0_plr_stat`：`0.8209 -> 0.8529`（`+0.0320`, `+3.89%`）
    - 软 E2E `z0_prof`：`0.3242 -> 0.3408`（`+0.0167`, `+5.14%`）；`I_{0,birks}` `-1.5985 -> -1.5554`；`I_{0,escale}` `+1.0864 -> +1.0645`。

### 4. 双 PyTorch 自动化测试、独立审计与归档路径

- `LCG_108_cuda`（`PyTorch 2.7.1`, CUDA）：`pytest tests/test_gen6_*.py` — **`92/92 PASSED`**（`0` fail, `0` skip；独立审计复现 `411.24s`）。
- `LCG_106_cuda`（`PyTorch 2.3.1`, CUDA）：`pytest tests/test_gen6_*.py` — **`92/92 PASSED`**（`0` fail, `0` skip；独立审计复现 `391.59s`）。
- 独立审计结论：`audit-stage345-p2v3`（`#493`）**PASS**（`0` Blockers、`0` Majors、3 条非阻塞 Minor、`14/14` YAML `config_sha256` 比特一致、`src/analysis/flavour/gen5/` 零修改）。
- 产物与归档路径：
  - v2 诊断归档：`/eos/home-x/xcheng/FASER/Pinpoint/results/gen6/diag_stage345_wave4_v2_sopa_archive/`
  - Gate-0 签名：`/eos/home-x/xcheng/FASER/Pinpoint/results/gen6/pre_train_audit_signoff.json`
  - Wave 4 v3 提交脚本：`/afs/cern.ch/user/x/xcheng/condor/Pinpoint/gen6_g6_0_pilots/submit_wave4_post_stage1_d2_tail.sub`
- **未测量项**：全量 3-shard（`r00:r01:r02`, `N=765,000`）$M=3$ 种子（`s42/s43/s44`）Wave 4 v3 在完整 `r10_dev_screen`（`N=253k`）与 `r11_dev_val`（`N=252.7k`）上的正式 `eval_profile.json` 指标及全量 E2E Asimov PLR 显著性均标注为 **`未测量`**；封存集 `r12/r13/r15/r>=16` 严格零读取。

---

## 阶段性结论

### 事实（有直接实验数据支持）

1. Wave 4 v2（`1590700.1`）已实证 INFERNO-v2 能在真实非线性端到端探测器系统误差下将硬分箱 Asimov PLR 提升 `+20.5%`、压缩 `birks`/`escale` 共线性 `27×`/`17×`；其 `T@1%` 退化确由无界 logit SOPA-S 的方差压缩漏洞、弱 Bernoulli KL 曲率与步数放大 `29×` 造成。
2. Stage 345 v3（有界 `[0,1]` SOPA-S + `gamma_s=1.0` + `logit_l2` 锚定 + `eval_every_steps=100` 全缓存 FP64 `warm_start_fisher`）在 Step-0 完全反转缩放漏洞（`c=1.0->0.2` 目标由单调下跌 `2.098->0.447` 变为严格递增 `0.494->6.087`），并在真实 `p0_clean_8m_s43` 匹配步数 `r00 -> r10` 闭环中同时实现 `T@1% +0.0014`、`T@0.1% +0.0009`、`z0_plr_stat +3.89%` 与真实非线性 E2E Asimov PLR `z0_plr_prof +8.24%`（`0.00%` 饱和、`stdr=0.979/0.981`）。
3. 全部 92 项 Gen6 自动化测试在 PyTorch `2.7.1` 与 `2.3.1` 均 `92/92` 通过，且 Stage-1 冻结主干与全部 14 份 YAML `config_sha256` 保持零变更。

### 假设（待全量 3-shard $M=3$ Wave 4 v3 验证）

1. 在完整 3-shard（`r00:r01:r02`, `N=765,000`, `epochs=4`, `eval_every_steps=100`）与独立 `r11_dev_val`（`N=252.7k`）上，$M=3$ 种子（`s42/s43/s44`）预计可稳定产出健康的 `phase2_hydralora_best_r10.pt`，并在消除小样本分箱方差后保持正向的 `T@1%`、`T@0.1%` 与端到端 PLR 显著性增益。

---

## 下一步计划

1. **Wave 4 v3 提交文件独立审计与发射**：对更新后的 `submit_wave4_post_stage1_d2_tail.sub`（`EPOCHS=4`）执行独立 30s 审计，通过后提交至 `bigbird20.cern.ch`（`JobPrio=28`，兼容 55 个 `bf16 >= 10 GB` 槽位含 `H100L MIG 1g.12gb`）。
2. **全量 $M=3$ 验收标准**：全部 3 个种子（`s42/s43/s44`）均写出非空 `phase2_hydralora_best_r10.pt` 及完整 `r10_dev_screen`/`r11_dev_val` `eval_profile.json`，并在 `r11_dev_val` 上验证相比冻结 Wave 0 `p0_clean_8m`（`T@1%=14.95%`, `F30=16.01%`）无判别退化且具备统计显著的 E2E Asimov PLR 系统误差稳健性提升。
3. **继续监控在途车队**：保持 HTCondor（`1588090..1588094`, `1590476`, `1590701`）与 Kubeflow 3/3 Stage 343 v3 Phase-0C 作业零干扰运行，待 Wave 1/2/3/4 完结后汇总进入下一阶段决策。
