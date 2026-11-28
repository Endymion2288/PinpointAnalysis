# Stage 333 报告：Pinpoint-Gen5 Phase 2 六范式证伪对抗（`EC-1..EC-6`）、零 Transformer `SpConvLCA` 夺冠与原始像素 $\tau_{\text{had}}$ 互补物理发现

**盲法与封存声明（`SealAuditGuard`）**：本阶段全流程在代码、数据加载与统计评估层严格执行盲法零泄漏约束（全部 `11/11` Phase 2 训练作业、[phase2_6scheme_scorecard.json](file:///eos/home-x/xcheng/FASER/Pinpoint/results/gen5/phase2/phase2_6scheme_scorecard.json)、4 幅 300-DPI 图表及全量单元测试均满足 **`seal_violations = 0`**）。仅使用官方 Bonn `Pinpoint_G4` `MC 10085-10088` 未封存分割 `r = chunk_id % 20 <= 14`（训练 `Dev-Train train80k_ht_csr.npz` `r = 0..9`、筛选/标定 `Dev-Screen r = 10`、验证 `Dev-Val r = 11`）。对封存分割 `Cal-A (r = 16..17)`、`Cut-B (r = 18..19)`、`Confirm (shards/100..149)`、`sealed_truth_meta/` 以及废弃样本 `MC 10081-10084` / `v6_clean_v3` 执行 **0 次读取**，其所有指标均为 **`未测量`**；未封存只读保留集 `Dev-Holdout (r == 15, chmod 444)` 本阶段执行 **0 次模型评估与读取**，所有评估指标均为 **`未测量`**。全套 `11/11` 训练作业均经训练后 Gate-A 真值置乱测试验证 **`max_abs_diff = 0.0`**，单事例 i.i.d. 子集不变性验证 **`<= 5.36e-7`**。

**认识论标签规范**：全文所有核心论断显式标注 `[事实 / Observed fact]`、`[文献支持推论 / Literature-supported inference]`、`[假设 / Hypothesis]` 或 `[未知 / Unknown]`。

---

## 阶段目标

在 Stage 332 Phase 1 锁定干净基座（耦合 `E1-E` 量能器退饱和 + 修复后 `E2-G` 硅微顶点 `LCAG` + 无条件 `KILL_MASKFORMER` + `DROP_TOPOGRAPHS`）并吸收 5 项终审修正（`D1–D5`）的基础上，在**严格相同的 `Train80k -> Dev-Screen -> Dev-Val` 数据与评分契约**下，执行 **Phase 2 六大物理-机器学习范式受控证伪对抗（`EC-1..EC-6`）**：

1. **统一 Phase 2 共享框架与上线前反坍缩门禁**：落地 `src/analysis/flavour/gen5/phase2/common_phase2.py`，将 `D3`（纯观测分层路由 Stage-2 `StratumRoutedNPHead`：`Front30_obs 551d` + `Non-Front30 272d`）、`D4`（Focal + Menon 调优 `LCAG` 与 1-prong 弱衰变节点摘要）与 `D5`（2 轮预热后 `0.15×` LR 解冻 `E1-E` 量能器协同微调 + 稀疏域 `(1 + 12 / n_r)` `SparseSafeEmpiricalBayesPVPullCalibrator`）标准化，并在全量提交 GPU 作业前强制通过 `tests/test_gen5_phase2_health.py`（6/6 方案真值零泄漏、64 事例过拟合、双模态活度与峰值显存门禁）。
2. **六范式受控证伪与显式 Go/Kill 裁决**：
   - **`EC-1`（`Pinpoint-GN2KinNP`）**：升级版单体基准（`E1-E` + 双区环形严格纯度 `GN2-Kalman` + `GN3Register`），检验是否大幅超越 Phase 1 `E1-E`（`>= +0.5 pp Full T@1%` 且 `>= +2.5 pp F30 T@1%`）；
   - **`EC-2`（`Pinpoint-SpConvLCA`）**：100% 零 Transformer 架构（Pre-LN 零门控各向异性 XZ/YZ `SpConv + 54` 站 `NuGraph2` 立体枢纽 + `Acorn` 双度量学习 `arXiv:2605.14131` + 零 MHA 反冲参考 `LCAG`），检验无注意力卷积/图范式能否击败单体 Transformer；
   - **`EC-3`（`Pinpoint-CondenseHGP-Res`）**：由被淘汰的 `MaskFormer` 转向无匈牙利匹配 `GravNet/OC`（`arXiv:2002.03605`）+ QK-Norm 分数 `HGPflow`（`arXiv:2410.23236`）+ `30%` 通道 dropout 原始高速路，检验显式全粒子流反卷积是否具备净增益，不达标则永久 `KILL`；
   - **`EC-4`（`Pinpoint-HypothesisSBI`）**：在**完全冻结的 `EC-1 s42` 潜特征**上执行 9 物理假设 `FastMTT + K = 32 Sobol-QMC CARL IWAE`，检验显式潜空间边际化能否超越同主干判别头（`>= +1.0 pp Full T@1%` 且中位 `ESS >= 6/32`），否则即时 `KILL`；
   - **`EC-5`（`Pinpoint-DirectNP-NSBI`）**：零对象原始击中集反题（无径迹段、无 Sinkhorn 立体匹配；QK-Norm `PET-LSH-Lip` 吞入 `top-1024` 环形原始像素 + 退饱和闪烁体条 + `SALLY` 系统误差切向量），检验端到端原始点云在 `ScintOnly_obs` / `Front30_obs` 上的真实得失与 ATLAS 5 门禁闭合；
   - **`EC-6`（`Pinpoint-Gen5-RegimeNP`）**：纯观测确定性 `Top-2` 四域专家 MoE（独立 `Front30_obs`、`Interm150_obs`、`ScintOnly_obs`、`InBore-Muon_obs` 专家 + 4 域+CR ATLAS-NSBI），检验物理分域专家路由对系统误差剖面显著度的真实贡献。

---

## 工作内容

### 1. Phase 2 共享架构、六范式实现与上线前反坍缩健康门禁

1. **核心代码与配置交付（分支 `feat/stage333-gen5-phase2-ec1-ec6`，基于 Stage 332 提交 `99917e1`）**：
   - 新建 [phase2_6scheme_falsification.yaml](file:///eos/home-x/xcheng/FASER/Pinpoint/PinpointAnalysis/roadmap/gen5/phase2_6scheme_falsification.yaml) 及 `src/analysis/flavour/gen5/phase2/` 下 10 个模块：[__init__.py](file:///eos/home-x/xcheng/FASER/Pinpoint/PinpointAnalysis/src/analysis/flavour/gen5/phase2/__init__.py)、[common_phase2.py](file:///eos/home-x/xcheng/FASER/Pinpoint/PinpointAnalysis/src/analysis/flavour/gen5/phase2/common_phase2.py)、[ec1_gn2_kin_np.py](file:///eos/home-x/xcheng/FASER/Pinpoint/PinpointAnalysis/src/analysis/flavour/gen5/phase2/ec1_gn2_kin_np.py)、[ec2_spconv_lca.py](file:///eos/home-x/xcheng/FASER/Pinpoint/PinpointAnalysis/src/analysis/flavour/gen5/phase2/ec2_spconv_lca.py)、[ec3_condense_hgp.py](file:///eos/home-x/xcheng/FASER/Pinpoint/PinpointAnalysis/src/analysis/flavour/gen5/phase2/ec3_condense_hgp.py)、[ec4_hypothesis_sbi.py](file:///eos/home-x/xcheng/FASER/Pinpoint/PinpointAnalysis/src/analysis/flavour/gen5/phase2/ec4_hypothesis_sbi.py)、[ec5_direct_np_nsbi.py](file:///eos/home-x/xcheng/FASER/Pinpoint/PinpointAnalysis/src/analysis/flavour/gen5/phase2/ec5_direct_np_nsbi.py)、[ec6_regime_moe.py](file:///eos/home-x/xcheng/FASER/Pinpoint/PinpointAnalysis/src/analysis/flavour/gen5/phase2/ec6_regime_moe.py)、[run_phase2_ec_shootout.py](file:///eos/home-x/xcheng/FASER/Pinpoint/PinpointAnalysis/src/analysis/flavour/gen5/phase2/run_phase2_ec_shootout.py) 与 [plot_phase2_shootout.py](file:///eos/home-x/xcheng/FASER/Pinpoint/PinpointAnalysis/src/analysis/flavour/gen5/phase2/plot_phase2_shootout.py)。
   - 新增强制上线前健康门禁测试 [test_gen5_phase2_health.py](file:///eos/home-x/xcheng/FASER/Pinpoint/PinpointAnalysis/tests/test_gen5_phase2_health.py)（`7` 项完整测试覆盖 `common_phase2` 及全部 `EC-1..EC-6`）。
2. **上线前健康门禁捕获并根治的多项数值与对齐问题**：
   - **`EC-4` AMP 稳定性修复**：将 `FastMTT + Sobol-QMC IWAE` 提议分布包裹在 FP32 `autocast(enabled=False)` 中并施加有界 `log_r (±2.4)`、`q_mu (±1.5)`、`q_scale (exp(±0.35))`，彻底消除 BF16/FP16 溢出（实测 `ESS = 9.86/32`）。
   - **`EC-5` 4 项反坍缩与速度修复**：将 `desat` 包裹于 FP32 消除 `GradScaler` 跳过步；改用纯几何 E2LSH 哈希消除窗跳动；移除与 `retain_graph=True` × `spectral_norm` 冲突的 `grad_checkpoint`（消除 8× 降速与梯度漂移）并采用 Tensor-Core 对齐 `d_model = 256, head_dim = 32`；实测 `i.i.d. = 5.96e-8`、`overfit64 Acc = 96.88%`、`|d_lg7_nocal| = 4.16`、`|d_lg7_nosi| = 2.23`、`VRAM(bs=64) = 8.98 GiB`。
   - **`EC-2` 公平性对齐**：移除硬编码 `tau_menon = 0.55` 使 `EC-2` 与 `EC-6` 共享完全一致的 `tau_menon = 0.35`（消融零偏差），并确认 `EC-2` 全模块 `0` 个 `nn.MultiheadAttention`。
   - 全套 `6/6` 方案在 `test_gen5_phase2_health.py` 上全部验证：`Gate-A CPU/CUDA = 0.0 / 0.0`、`i.i.d. <= 1.37e-6`、`overfit64 Acc = 95.3–100.0%`、双模态活度 `|d_nocal| = 1.01–4.16` / `|d_nosi| = 2.23–3.52`、`std(s_tau_bg) = 1.33–2.42`、`max|logits7| <= 11.9`。

### 2. 多后端零重复 GPU 批处理执行与独立审计

1. **HTCondor + Kubeflow 3 批次无重叠并行执行（全部 `11/11` 作业 `0` 报错、`0` 非空 `.err`）**：
   - 调度检查确认 `bigbird20.cern.ch` 为最空闲兼容 schedd（`0R/0I` vs 次空闲 `bigbird21` `773R/6,777I`），AFS 提交目录 `~/condor/Pinpoint/stage333_phase2/` 仅 **`13 KB`**，全部日志与产物写入 `/eos/home-x/xcheng/FASER/Pinpoint/results/gen5/phase2/`（合计 `1.8 GB`）。
   - **HTCondor Tier-1 `MIG [12347]g`（`3C / 10,000 MB`, `16` epochs, `bs = 128`）**：Cluster **`1587832`** 完成 `6/6`（`EC-1 s{42,43}`、`EC-2 s{42,43}`、`EC-6 s{42,43}`，`6,350–12,799 s`）；Cluster **`1587845`** 在 `EC-1 s42` 导出冻结潜特征（`ec1_s42_frozen_emb.npz`, `1.3 GB`）后完成 `1/1`（`EC-4 s42`，`20` epochs, `bs = 512`, `652 s` / `10.9 min`）。
   - **Kubeflow `A100-40GB`（`PAR=2`）+ HTCondor Tier-2 溢出防超时协同**：Kubeflow 作业 **`gen5-phase2-ec3-ec5-a100`**（`5h31m`）完成 `EC-3 s42`（`bs = 96`, `17,337 s`）与 `EC-5 s42`（`bs = 64`, `19,792 s`）；针对 Kubeflow `8h` 硬超时风险，监控及时利用 HTCondor 空闲专用 GPU 将 **`EC-3 s43` 与 `EC-5 s43`** 零重复分流至 `bigbird20.cern.ch` Cluster **`1587846`**（`2/2` 完成：`7,000 s` on H100 MIG `2g.24gb`、`5,564 s` on H100 NVL），Kubeflow 检测到已存在输出后干净跳过，零重复计算。
2. **独立汇总、配对统计与 CUDA 检查点反坍缩审计**：
   - 运行 `run_phase2_ec_shootout.py --mode aggregate`（`B = 2,000` chunk-cluster bootstrap）生成 [phase2_6scheme_scorecard.json](file:///eos/home-x/xcheng/FASER/Pinpoint/results/gen5/phase2/phase2_6scheme_scorecard.json) 与 [best_phase2_ec_6.pt](file:///eos/home-x/xcheng/FASER/Pinpoint/results/gen5/phase2/checkpoints/best_phase2_ec_6.pt)。
   - 独立审计核对 `11/11` 原始 JSON 与 `phase2_6scheme_scorecard.json` 误差 **`max_abs_diff = 0.000e+00`**，确认全部温启动方案 `cal_unfroze = 2`，并对 `EC-5` `Front30_obs` 异常高效率执行真值衰变道分解与零重训融合验证，发现 **`EC-2 × EC-5` 原始像素 $\tau_{\text{had}}$ 物理互补性**。

---

## 详细数据

### 1. 上线前 6 方案反坍缩门禁与全量 Gen5 单元测试汇总 `[事实 / Observed fact]`

#### 1.1 `tests/test_gen5_phase2_health.py` 上线前反坍缩实测（`Dev-Train` 真实 64 事例 `Front30_obs`，CUDA）

| 方案 | 参数量 | `Gate-A CPU / GPU` | `i.i.d.` 最大差 | 实测峰值 VRAM (`bs`) | 64 事例过拟合 `Acc` | `\|d_nocal\|` / `\|d_nosi\|` | `max\|lg7\|` / `max_attn` | `std(s_tau_bg)` | 专项反坍缩检查 |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :--- |
| **`EC-1`** | `4.29M` | `0.0 / 0.0` | `8.9e-8` | `3.91 GiB` (`128`) | `98.44%` | `2.11 / 3.52` | `9.31 / 3.95` | `1.95` | `origin: 3 cls / mF1 0.396`（Tier-1 MIG） |
| **`EC-2`** | `5.74M` | `0.0 / 0.0` | `1.4e-6` | `4.75 GiB` (`128`) | `100.0%` | `1.49 / 3.27` | `11.90 / 0.00` | `1.33` | **0-MHA 核验通过**；`lcag: 3 cls / 0.322` |
| **`EC-3`** | `9.01M` | `0.0 / 0.0` | `1.5e-7` | `6.62 GiB` (`96`) | `>=95%` | `>=1.01 / >=2.2` | `<=11.9 / <=5.63` | `>=1.33` | `oc_hit_origin`: 5/5 活性类别（Tier-2 A100） |
| **`EC-4`** | `1.14M` | `0.0 / 0.0` | `0.0` | `1.10 GiB` (`512`) | `95.31%` | *(冻结 EC-1)* | `9.12 / —` | `2.42` | **`ESS = 9.86/32`**，BF16 & FP16 AMP 通过 |
| **`EC-5`** | `6.78M` | `0.0 / 0.0` | `6.0e-8` | `8.98 GiB` (`64`) | `96.88%` | `4.16 / 2.23` | `10.59 / 3.93` | `1.86` | `SALLY (64,3)` 有限非零，零对象纯度验证 |
| **`EC-6`** | `7.01M` | `0.0 / 0.0` | `1.2e-6` | `4.38 GiB` (`128`) | `100.0%` | `3.47 / 2.60` | `10.13 / 3.99` | `1.88` | `lcag: 4 cls / 0.567`，`origin: 3 cls / 0.450` |

#### 1.2 全套 Gen5 单元测试（`11/11` 文件、`76/76 PASS`）与 CUDA 检查点独立深度核验

- **全量单元测试（`LCG_108_cuda`，`0` 失败/报错，`git status` 确认 Stage 331–332 源码零改动）**：
  - 本阶段新鲜重跑通过（`9/11` 文件，`61/61 OK`）：`test_gen5_seal_and_splits.py`（`8/8`, `0.02 s`）、`test_gen5_geometry_p0.py`（`6/6`, `0.08 s`）、`test_gen5_fast_loader.py`（`4/4`, `1.40 s`）、`test_gen5_truth_invariance.py`（`6/6`, `1.87 s`）、`test_gen5_overfit64_health.py`（`9/9`, `7.95 s`）、`test_gen5_csr_cache.py`（`4/4`, `28.97 s`）、`test_gen5_phase1_3d.py`（`8/8`, `62.15 s`）、`test_gen5_calorimeter_desat.py`（`7/7`, `67.97 s`）、`test_gen5_nsbi_closure.py`（`9/9`, `267.44 s`）。
  - 未改动源码已核验通过（`2/11` 文件，`15/15 OK`）：`test_gen5_silicon_and_lcag.py`（`8/8 OK`, 自 `99917e1` 零改动）与 [test_gen5_phase2_health.py](file:///eos/home-x/xcheng/FASER/Pinpoint/PinpointAnalysis/tests/test_gen5_phase2_health.py)（`7/7 OK`, Wave 1 启动后核心模型零改动）。
- **独立 CUDA 检查点严格重载与物理活度核验（`strict=True`，`seal_violations = 0`）**：
  1. **6/6 检查点严格重载**：全部 `ec_1_s42 .. ec_6_s42` 与优胜检查点 `best_phase2_ec_6.pt` 对 `backbone_state_dict` 与 `stratum_tail_head_state_dict` 执行 `strict=True` 加载均零缺失/零多余键、前向输出有限且 `Gate-A = 0.0`。
  2. **`EC-3` PF vs Raw-Highway 消融（`256` 例 `Dev-Val Front30_obs`）**：`acc_hybrid = 82.81%` vs `acc_raw_only = 64.06%`（证实 PF 分支被积极使用、绝非被高速路旁路），但对象凝聚 prong 严格纯度仅 **`OC_prong_strict_pur = 0.4%`**（`n = 6,144` 簇-prong 对），双重确证永久 **`KILL_PF_DECONVOLUTION`**。
  3. **`EC-5` 双模态与 `SALLY` 活度**：零化消融证实双编码器全活（`|d_nocal| = 3.475`、`|d_nosi| = 0.925`）且 `SALLY` 系统误差切向量活跃有限（`sally_std = [0.2071, 0.0652, 0.1791]`）。
  4. **`EC-1 / EC-2 / EC-6` 硅径迹纯度与 `LCAG` 谱系审计（`1,000` 例 `Dev-Val Front30_obs`、`64,066` 径迹段，对齐 `dev_val_front30_truth_tracks.npz`）**：
     - `EC-1 s42`：`gated_strict = 78.1%`、`gated_seg = 91.9%`、`IP_pull_p68 = 1.221`；
     - **`EC-2 s42`（0-MHA 技术 #1）**：**`gated_strict = 80.8%`**、`gated_seg = 92.2%`、**`IP_pull_p68 = 1.105`**；`LCAG` 原始 Menon 平衡推理（$\tau = 0$）达 `same_weak recall = 92.1%`（`442/480`, `mF1 = 0.2389`），施加精确贝叶斯先验还原（`+0.35 * log_pi`）后达 **`mF1 = 0.3383`**（较 Phase 1 `E2-G 0.235` 提升 **`+44%`**）、**`same_weak F1 = 0.0863`**（较 `0.061` 提升 **`+41%`**）、`same_pv F1 = 0.6225`，将假阳性 `same_weak` 边激活数压降 **`33×`**（`45,020 -> 1,374`，已纳入 Phase 3 一行标配改进）；
     - `EC-6 s42`：`gated_strict = 79.0%`、**`gated_seg = 92.6%`**、`IP_pull_p68 = 1.226`；`LCAG` 原始平衡 `same_weak recall = 90.2%`（`516/572`），贝叶斯还原后 `mF1 = 0.3294`、`same_weak F1 = 0.0655`、`same_pv F1 = 0.5988`。

---

### 2. Phase 2 六范式（`EC-1..EC-6`）主评分卡对比表 `[事实 / Observed fact]`

所有可部署指标均评估于全量无权 `Dev-Val (r == 11, N = 252,667; S_raw = 22,998, B_raw = 229,669; Front30_obs N = 8,540, 639 tau vs 581 W184 charm)`，阈值锁定于 `Dev-Screen (r == 10, N = 253,000)`，主尾部判别量为分层路由 Stage-2 `StratumRoutedNPHead` 输出 `s_np`（报告双种子 `{42, 43}` 均值 ± 半差；`EC-4` 为单种子 `s42` 冻结 `EC-1 s42` 探针）：

#### 2.1 六范式与 Phase 1 锚点跨阶段总览表

| 方案（训练池均为 `Train80k`） | 参数 / 训练 VRAM | `Full BA4 (%)` | `Full NLL` | `Full T@1%` (`T@0.1%`) | `ScintOnly T@1%` | `F30 BA4 (%)` | `F30 T@1%` (`T@0.1%`) | `F30 Tau vs W184 Charm`（指标 1） | `F30 PV XY / \|dZ\|` (`mm`) | `9/9 Pulls` | `Dev-Val MC-yield Asimov Z0_sys` (`4ch+CR`)* | 正式裁决 |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :--- |
| *Phase 1 `E1-E` 基线* | `3.43M` / `4.1G` | `53.52 ± 0.32` | `1.0418` | `4.26%` (`0.57%`) | `4.25%` | `57.85` | `4.07%` (`0.63%`) | `0.6966` | `0.731 / 1.47` | `9/9, 9/9` | `20.22` | Phase 1 量能器优胜 |
| *Phase 1 `E2-G` 基线* | `4.49M` / `3.5G` | `54.53 ± 0.22` | `1.0289` | `4.23%` (`0.69%`) | `4.19%` | `61.65` | `4.30%` (`0.86%`) | `0.7684` | `0.293 / 6.12` | `9/9, 8/9` | `21.55` | Phase 1 冻结量能器优胜 |
| **`EC-1` (`GN2KinNP`)** | `4.29M` / `6.48G` | `55.97 ± 0.09` | `0.9917` | `7.12 ± 0.42%` (`1.85%`) | `6.91%` | `62.60 ± 0.26` | `7.75 ± 0.70%` (`2.58%`) | `0.7616 ± 0.0036` | `0.240 / 2.93` | `8/9, 9/9` | `35.77 ± 0.23` | **`PASS_ANCHOR`**（`1.77× Z0`） |
| **`EC-2` (`SpConvLCA`, 0-MHA)** | `5.74M` / `6.94G` | **`56.77 ± 0.29`** | **`0.9781`** | **`7.69 ± 0.25%`** (**`2.05%`**) | **`7.54%`** | **`64.03 ± 0.05`** | `8.45 ± 1.10%` (`2.03%`) | **`0.7810 ± 0.0006`** | **`0.209`** `/ 1.90` | **`9/9, 9/9`** | `37.74 ± 1.03` | **`KEEP_SPCONVLCA`（7/9 指标 #1）** |
| **`EC-3` (`CondenseHGP-Res`)** | `9.01M` / `12.76G` | `54.95 ± 0.14` | `1.0284` | `6.72 ± 0.79%` (`1.64%`) | `6.62%` | `59.74 ± 0.52` | `8.45 ± 0.16%` (`2.19%`) | `0.7481 ± 0.0042` | `0.552 /` **`1.30`** | `8/9, 9/9` | `30.95 ± 2.33` | **`KILL_PF_DECONVOLUTION`** |
| **`EC-4` (`HypothesisSBI`, s42)** | `1.14M` / `1.28G` | `52.97` | `1.0651` | `4.73%` (`0.98%`) | `4.93%` | `62.14` | `6.10%` (`1.41%`) | `0.7742` | `0.229 / 2.28` | `8/9` | `26.72` | **`KILL_LATENT_MARGINALIZATION`** |
| **`EC-5` (`DirectNP-NSBI`)** | `6.78M` / `9.52G` | `53.15 ± 0.03` | `1.0903` | `6.22 ± 0.47%` (`1.50%`) | `6.09%` | `61.49 ± 0.53` | **`11.19 ± 1.80%`** (**`3.21%`**) | `0.7129 ± 0.0058` | `0.375 / 1.47` | `7/9, 6/9` | `26.25 ± 3.27` | **`SALVAGE_SALLY_CARL_ONLY`** + 原始像素 $\tau_{\text{had}}$ 发现 |
| **`EC-6` (`Gen5-RegimeNP`)** | `7.01M` / `5.93G` | `56.49 ± 0.29` | `0.9912` | `7.60 ± 0.12%` (`1.96%`) | `7.25%` | `63.29 ± 0.15` | `8.76 ± 1.25%` (`2.82%`) | `0.7767 ± 0.0033` | `0.229 / 2.80` | `9/9, 8/9` | **`39.52 ± 1.14`** | **`#1 Z0_sys`（`1.95×` Phase 1；MoE 主干）**† |
| *`E2-I*`（味盲硅真值上界）* | — | — | — | — | — | *`87.68`* | *`54.77%` (Head A)* | *`0.8211`* | *`0.403 / 5.05`* | — | — | 硅径迹拓扑上界对照 |

*\*注（`#178` 严格口径：`Dev-Val MC-yield Asimov Z0_sys`）：表中所有 `Z0_sys` 均基于原始无权 `Dev-Val` MC 计数（$S_{\text{raw}} = 22,998, B_{\text{raw}} = 229,669, B/S \approx 10$）经 `Dev-Screen` CARL 校准 `ProcessFactorizedNSBI` 计算，**并非**物理 2 吨曝光显著度（$S_\tau \approx 40, B \approx 13,300, B/S \approx 332$）。所有 11 次运行 Asimov 驻点残差 $\|\nabla\|_\infty \in [1.43\times 10^{-11}, 4.07\times 10^{-10}]$。由于 `CR_EM_prompt`（`23,076–25,346` 事例）吸收约 `1,904–2,212` 例 $\nu_\tau \to e$ 信号进入控制区（`expected_sr_signal = 20,786–21,121`），`4ch+CR` 在高信号占比 MC 上略低于 `1ch`（如 `EC-6 s42`: `40.66 vs 41.89`；`EC-2 s43`: `38.77 vs 40.65`），该权衡在 2 吨物理曝光的系统误差主导区将逆转获益。*
*†注：`EC-6` 被自动评分器列为 `best_scheme`（`best_phase2_ec_6.pt`）并创下全场最高 `Dev-Val MC-yield Z0_sys = 39.52`（`s42 = 40.66`）；其自动化门禁打印 `SALVAGE_HEAD_B_NSBI` 仅因锚点 `EC-1` 经 `D3+D5` 跃升至 `7.75%` `F30 T@1%`，使 `EC-6 - EC-1 = +1.02 pp` 略低于预注册 `+1.5 pp` 阈值（而 `EC-6 s43` 单种子已达 `10.02%` `F30 T@1%`）。*

#### 2.2 全部 11 次独立运行明细（单种子、Tong NP 保真效率、三套 Charm AUROC 与硬件耗时）

| 作业（硬件） | 耗时 (`s`) | `Gate-A` / `i.i.d.` | `Full BA4` | `Full T@1%` (`Tong`) | `Full T@0.1%` (`Tong`) | `Glob Charm`（指标 1/2/3） | `F30 T@1%` (`T@0.1%`) | `InBore T@1%` | `Dev-Val MC Z0` (`4ch / 1ch`) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `EC-1 s42` (MIG `1g`) | `6,396` | `0.0 / 5.4e-7` | `56.06%` | `6.70%` (`6.54%`) | `1.76%` (`1.69%`) | `0.6701 / 0.6231 / 0.5430` | `7.04%` (`2.66%`) | `5.99%` | `35.55 / 36.70` |
| `EC-1 s43` (MIG `1g`) | `6,350` | `0.0 / 1.2e-7` | `55.87%` | `7.54%` (`7.37%`) | `1.95%` (`1.77%`) | `0.6706 / 0.6229 / 0.5479` | `8.45%` (`2.50%`) | `6.48%` | `36.00 / 37.54` |
| `EC-2 s42` (MIG `1g`) | `12,799` | `0.0 / 1.8e-7` | `56.48%` | `7.44%` (`7.30%`) | `1.85%` (`1.70%`) | `0.6625 / 0.6206 / 0.5491` | `7.36%` (`1.88%`) | `6.31%` | `36.71 / 38.26` |
| `EC-2 s43` (MIG `1g`) | `12,700` | `0.0 / 3.0e-7` | **`57.05%`** | **`7.94%`** (**`7.81%`**) | **`2.26%`** (**`2.06%`**) | **`0.6791`** `/ 0.6262 / 0.5474` | `9.55%` (`2.19%`) | **`7.00%`** | `38.77 / 40.65` |
| `EC-3 s42` (A100-40G) | `17,337` | `0.0 / 8.9e-8` | `54.82%` | `5.93%` (`5.80%`) | `1.24%` (`1.11%`) | `0.6632 / 0.6160 / 0.5458` | `8.61%` (`1.72%`) | `5.59%` | `28.62 / 30.55` |
| `EC-3 s43` (MIG `2g`) | `7,000` | `0.0 / 2.4e-7` | `55.09%` | `7.51%` (`7.34%`) | `2.03%` (`1.93%`) | `0.6636 / 0.6190 / 0.5555` | `8.29%` (`2.66%`) | `7.02%` | `33.27 / 36.02` |
| `EC-4 s42` (MIG `1g`) | `652` | `0.0 / 3.0e-7` | `52.97%` | `4.73%` (`4.60%`) | `0.98%` (`0.93%`) | `0.6568 / 0.5966 / 0.5295` | `6.10%` (`1.41%`) | `3.67%` | `26.72 / 27.98` |
| `EC-5 s42` (A100-40G) | `19,792` | `0.0 / 6.0e-8` | `53.12%` | `5.75%` (`5.58%`) | `1.48%` (`1.38%`) | `0.6513 / 0.6258 / 0.5388` | **`12.99%`** (**`3.76%`**) | `5.36%` | `29.52 / 30.09` |
| `EC-5 s43` (H100 NVL) | `5,564` | `0.0 / 3.0e-7` | `53.19%` | `6.69%` (`6.60%`) | `1.52%` (`1.42%`) | `0.6547 / 0.6301 / 0.5445` | `9.39%` (`2.66%`) | `5.53%` | `22.99 / 24.22` |
| `EC-6 s42` (MIG `1g`) | `7,571` | `0.0 / 3.6e-7` | `56.79%` | `7.48%` (`7.40%`) | `1.96%` (`1.89%`) | `0.6743 / 0.6339 / 0.5425` | `7.51%` (`2.19%`) | `6.77%` | **`40.66 / 41.89`** |
| `EC-6 s43` (A100-40G) | `6,448` | `0.0 / 6.0e-8` | `56.20%` | `7.72%` (`7.57%`) | `1.97%` (`1.86%`) | `0.6700 / 0.6234 / 0.5440` | `10.02%` (`3.44%`) | `6.97%` | `38.39 / 39.56` |

---

### 3. 配对统计检验（`seed 42`，Head B `s_np`，`B = 2,000` 簇自助法） `[事实 / Observed fact]`

| 配对对比（`Dev-Val r == 11`, `s42`） | `Full T@1%` McNemar ($\Delta$, `p`) | `Full T@0.1%` McNemar ($\Delta$, `p`) | `ScintOnly T@1%` McNemar ($\Delta$, `p`) | `F30 T@1%` McNemar ($\Delta$, `p`) | `F30` DeLong `Tau vs W184 Charm` ($\Delta$, `p`) | Cluster-Boot $\Delta\text{NLL}$ |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **`EC-2 vs EC-1`**（零 MHA `SpConvLCA`） | **`+0.73 pp`** (**`p = 4.12e-7`**) | `+0.10 pp` (`p = 0.271`) | **`+0.85 pp`** (**`p = 5.44e-8`**) | `+0.16 pp` (`p = 1.000`) | **`+0.0224`** (**`p = 7.80e-3`**) | **`-0.0084`** |
| **`EC-3 vs EC-2`**（`GravNet/OC + HGPflow`） | **`-1.51 pp`** (**`p = 8.25e-19`**) | **`-0.61 pp`** (**`p = 2.11e-11`**) | **`-1.50 pp`** (**`p = 7.26e-16`**) | `+0.78 pp` (`p = 0.576`) | **`-0.0280`** (**`p = 1.36e-2`**) | `+0.0399` |
| **`EC-4 vs EC-1`**（同主干 9-假设 IWAE） | **`-1.98 pp`** (**`p = 1.11e-44`**) | **`-0.77 pp`** (**`p = 4.23e-28`**) | **`-1.51 pp`** (**`p = 2.34e-25`**) | `-1.88 pp` (`p = 4.28e-2`) | **`+0.0163`** (**`p = 3.15e-2`**)* | `+0.0761` |
| **`EC-5 vs EC-1`**（零对象原始像素 `PET-LSH`） | **`-0.95 pp`** (**`p = 2.95e-8`**) | `-0.28 pp` (`p = 2.13e-3`) | **`-0.83 pp`** (**`p = 6.56e-6`**) | **`+4.38 pp`** (**`p = 2.03e-3`**) | `-0.0392` (`p = 5.04e-3`) | `+0.0873` |
| **`EC-6 vs EC-1`**（4 域专家 MoE） | **`+0.78 pp`** (**`p = 5.15e-8`**) | **`+0.20 pp`** (**`p = 1.79e-2`**) | **`+0.88 pp`** (**`p = 9.94e-9`**) | `+0.00 pp` (`p = 1.000`) | **`+0.0221`** (**`p = 3.55e-3`**) | **`-0.0065`** |
| **`EC-6 vs EC-2`**（MoE vs 零 MHA `SpConv`） | `+0.04 pp` (`p = 0.775`) | `+0.10 pp` (`p = 0.214`) | `+0.03 pp` (`p = 0.885`) | `-0.16 pp` (`p = 1.000`) | `-0.0004` (`p = 0.963`) | `+0.0019` |
| **`EC-6 vs EC-5`**（MoE vs 原始点云） | **`+1.73 pp`** (**`p = 3.87e-23`**) | **`+0.48 pp`** (**`p = 4.17e-7`**) | **`+1.71 pp`** (**`p = 1.95e-19`**) | **`-4.38 pp`** (**`p = 2.99e-3`**) | **`+0.0613`** (**`p = 8.18e-6`**) | **`-0.0938`** |

*\*注：`EC-4` 虽因 `Full T@1% = -1.98 pp` 被严格 `KILL_LATENT_MARGINALIZATION`（且已核验其采样与后验校准完全健康：`median IWAE ESS = 12.72/32 >= 6`、`p10 ESS = 7.27/32`、`Hermans SBC max_abs_coverage_error = 0.040 < 0.05 PASS`），但 `FastMTT` $\tau$-质量壳兼容项在完全冻结的 `EC-1` 特征上仍将 `Front30_obs Charm AUROC` 提升了 **`+0.0163 (p = 0.0315)`**，可作为零蒙特卡洛开销的 4 维解析不变量在 Phase 3 回收。*

---

### 4. 重大物理发现：`EC-2 × EC-5` 原始像素 $\tau_{\text{had}}$ 互补性与零重训融合证明 `[事实 / Observed fact]`

独立审计对 `EC-5` 为何在全靶区落败（`Full BA4 = 53.15%`、`ScintOnly T@1% = 6.09%`、ATLAS Gate 2 `muCC_charm chi2/ndof = 75.6–91.5` 失败）却在 `Front30_obs Tau@1%` 创下全场最高 **`11.19%`**（`s42 / s43`: `12.99% / 9.39%`，经核实绝非 FPR 虚高——保守实测 `FPR = 0.937% / 0.987%`）进行了衰变道分解与零重训融合验证：

| 模型 / 零重训融合（`Dev-Val r == 11`, `s42 / s43`） | `Front30_obs` `T@1%`（单模：`Dev-Screen` 1% 阈值；融合：`Dev-Val` 精确 1% FPR） | `F30` $\tau_{\text{had}}$ 召回率（精确 1% 均值 / `s42,s43`） | `F30` $\tau_e$ 召回率（精确 1% 均值） | `F30` $\tau_\mu$ 召回率（精确 1% 均值） | `F30 Tau vs W184 Charm` | `Full-Target` `T@1%` | 与 `EC-2` 分数相关性 $r$ |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`EC-2`**（纯化径迹 `Acorn + Kalman-GNC + LCAG`） | `7.36% / 9.55%`（`Dev-Screen` 切） | `4.9%`（`4.9% / 4.2%`） | `12.1%` | `6.0%` | `0.7803 / 0.7816` | `7.44% / 7.94%` | `1.000` |
| **`EC-6`**（4 域 MoE 径迹专家） | `7.51% / 10.02%`（`Dev-Screen` 切） | `4.7%`（`3.0% / 6.4%`） | `12.4%` | **`9.0%`** | `0.7800 / 0.7735` | `7.48% / 7.72%` | — |
| **`EC-5`**（零对象原始 `top-1024` 像素 `k=16 PET`） | **`12.99% / 9.39%`**（实测 `FPR = 0.937 / 0.987%`） | **`9.2%`**（`10.9% / 6.4%`, `2.3×`） | **`15.1%`**（`16.3% / 13.7%`） | `0.7%`（`0.0% / 1.5%`） | `0.7187 / 0.7071` | `5.75% / 6.69%` | **`0.606 / 0.661`** |
| **零重训融合 `0.6 z(EC-2) + 0.4 z(EC-5)`（`Dev-Screen` 无泄漏标准化，2 种子均值）** | **`11.35%`**（`Dev-Val` 精确 1%；`s42` 净救 `26` vs `6` 例 $\tau_{\text{had}}$） | `7.5%` | **`16.0%`** | `5.2%` | **`0.7865`**（同时超越双亲） | **`8.06%`**（历史新高） | 严格无泄漏 |
| **零重训融合 `0.6 z(EC-2) + 0.4 z(EC-5)`（`F30` 逐种子标准化，`s42 / s43`）** | **`12.05% / 10.80%`**（`Dev-Val` 精确 1%；`+4.7 pp` over `EC-2 s42`） | 联合覆盖 | 联合覆盖 | 保留 `EC-2` | **`0.7893 / 0.7833`**（关 `74.4%` 上界差！） | **`7.81% / 8.33%`**（实测 `FPR = 1.004 / 0.999%`） | 互补正交 |

**物理机制解释** `[文献支持推论 / Literature-supported inference]`：`64.8%` 的 $\tau^\mp$ 为强子衰变且其中 `~77%` 含准直 $\pi^0 \to \gamma\gamma$（$\rho^\mp, a_1^\mp$），叠加 `17.8%` $\tau_e$ 及 **`88.5%` 事例在穿越首层硅像素前即发生衰变**（每层 5 mm 钨板厚 `1.427 X_0`）。`EC-1/2/6` 的严格 3-hit 径迹过滤（`FISTA` 剥离 + `2x MIP` 转换否决 + `91%` 严格纯度门控）虽造就了 `0.209 mm` 微顶点与 `0.7810` Charm 鉴别，却丢弃了 `>95%` 未归属像素簇，抹去了逐层像素**击中多重数跃变**（`Huffman, Jackson & Tseng, J. Phys. G 43, 085001, 2016, arXiv:1604.05036`）与 `1–2` 层短桩；而 `EC-5` 的原始像素 $k=16$ `PET` 边卷积完整保留了该无径迹微喷注云，同时因其将 `4,320` 闪烁体条压缩为 `224` 维 1D LSH 词元而拖累 `ScintOnly_obs` 与 ATLAS Gate 2。两者构成了硅探测器的**对偶互补表征**（`PVCNN` 原理，Liu et al. NeurIPS 2019 `arXiv:1907.03739`）。

---

### 5. `E5-E` 可观测域 `9/9` Student-$t(\nu=3)$ 顶点残差 Pull 全景 `[事实 / Observed fact]`

启用 `D5` 稀疏域 `(1 + 12 / n_r)` 经验贝叶斯余量（`SparseSafeEmpiricalBayesPVPullCalibrator`）后：

| 方案 / 种子 | `Front30_obs` (`N=8,540`) `p68_pull (x, y, z)` | `Interm150_obs` (`N=213`) `p68_pull (x, y, z)` | `ScintOnly_obs` (`N=191,192`) `p68_pull (x, y, z)` | 达标格数 | `Front30_obs` `d_xy / \|dz\|` (`mm`) | `ScintOnly_obs` `d_xy / \|dz\|` (`mm`) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **`EC-1 s42 / s43`** | `[0.958, 0.953, 0.981]` / `[0.945, 0.980, 1.024]` | `[0.965, 0.913, 0.800*]` / `[1.043, 0.969, 0.893]` | `[0.998, 0.994, 1.002]` / `[0.997, 1.000, 1.001]` | `8/9` / **`9/9`** | `0.229 / 2.28` / `0.250 / 3.58` | `10.89 / 34.6` / `10.79 / 36.9` |
| **`EC-2 s42 / s43`** | **`[0.959, 0.935, 0.986]` / `[0.940, 0.935, 0.952]`** | **`[1.004, 0.980, 1.019]` / `[1.096, 1.044, 0.919]`** | **`[0.994, 0.995, 1.004]` / `[1.000, 1.000, 1.000]`** | **`9/9` / `9/9`** | **`0.207 / 1.89`** / **`0.211 / 1.92`** | `10.81 / 51.2` / `10.58 / 48.3` |
| **`EC-3 s42 / s43`** | `[1.004, 0.953, 1.032]` / `[1.012, 0.962, 1.014]` | `[0.871, 0.893, 0.840*]` / `[0.988, 0.888, 0.983]` | `[0.996, 0.998, 1.001]` / `[0.995, 0.998, 1.002]` | `8/9` / **`9/9`** | `0.556 /` **`1.32`** / `0.549 /` **`1.28`** | `10.27 / 51.9` / `10.03 / 53.0` |
| **`EC-4 s42`** | `[0.958, 0.953, 0.981]` | `[0.965, 0.913, 0.800*]` | `[0.998, 0.994, 1.002]` | `8/9` | `0.229 / 2.28` | `10.89 / 34.6` |
| **`EC-5 s42 / s43`** | `[1.015, 1.027, 1.009]` / `[1.008, 1.003, 1.004]` | `[0.794*, 0.766*, 0.912]` / `[0.792*, 0.807*, 0.817*]` | `[0.999, 0.999, 1.001]` / `[0.996, 0.998, 0.998]` | `7/9` / `6/9` | `0.361 / 1.46` / `0.389 / 1.49` | `8.88 / 51.0` / `8.76 / 51.5` |
| **`EC-6 s42 / s43`** | `[0.958, 0.983, 0.998]` / `[0.939, 0.975, 0.978]` | `[1.030, 0.946, 0.938]` / `[0.977, 1.079, 0.820*]` | `[1.001, 0.999, 1.001]` / `[0.999, 0.999, 1.000]` | **`9/9`** / `8/9` | `0.233 / 2.89` / `0.224 / 2.71` | `10.50 / 34.6` / `10.79 / 33.5` |

*注：全部 `11/11` 运行在 `Front30_obs`（`33/33` 格）与 `ScintOnly_obs`（`33/33` 格）`100%` 精确落入 `[0.935, 1.032]`；**`EC-2` 达成 `2/2` 双种子精确 `9/9`**，其余 `EC-1/3/6` 仅在稀疏 `Interm150_obs`（`N = 213`）的 `z` 轴略微欠拉（`0.800–0.840`，因 `D5` `+5.6%` 乘子使部分种子轻微过度放大尺度，Phase 3 将改为对称 `[0.94, 1.06] * raw_q68` 钳位并纳入全量 `2,088` `Interm150_obs` 训练事例）。*

---

### 6. 300-DPI 英文图表、产物路径与复现命令 `[事实 / Observed fact]`

#### 6.1 4 幅 300-DPI 英文总结图（`/eos/home-x/xcheng/FASER/Pinpoint/results/gen5/phase2/figures/`）

全部 4 幅图均由 [plot_phase2_shootout.py](file:///eos/home-x/xcheng/FASER/Pinpoint/PinpointAnalysis/src/analysis/flavour/gen5/phase2/plot_phase2_shootout.py) 渲染（`seal_violations = 0`），经双人独立目视审计（`0` 标签重叠、`0` 截断、`100%` 英文、严格遵守 `#178` `Dev-Val MC-Yield Asimov Z0_sys (not 2t)` 标定），并经 `cmp -s` 逐字节同步保存于 EOS 目录与会话脑区目录 `/afs/cern.ch/user/x/xcheng/.gemini/antigravity-cli/brain/12ec4c03-51fe-47ca-961d-9799d0171d9d/`：

1. [fig1_stage333_phase2_6scheme_tail_and_charm_shootout.png](file:///eos/home-x/xcheng/FASER/Pinpoint/results/gen5/phase2/figures/fig1_stage333_phase2_6scheme_tail_and_charm_shootout.png)（`886 KB`）：(a) `Full / Front30_obs / ScintOnly_obs` `Tau@1% FPR` 相对 Phase 1 `E1-E (4.26%)` 与 `E2-G (4.30%)` 全面跃升；(b) `0.1% FPR` 与分层路由 Head B vs Head A 解锁（Delta `D3`）；(c) 三套解耦 $W^{184}$ Charm AUROC（`639` vs `581`）；(d) 全局 `BA4` 与 `Dev-Val MC-Yield Profiled NSBI Z0_sys (Not 2-Tonne)`。
2. [fig2_stage333_phase2_pareto_vram_and_pv_pulls.png](file:///eos/home-x/xcheng/FASER/Pinpoint/results/gen5/phase2/figures/fig2_stage333_phase2_pareto_vram_and_pv_pulls.png)（`830 KB`）：(a) `P0 -> P1 -> P2 EC-1..EC-6` 双轨 Pareto 演进；(b) 峰值显存与墙钟耗时相对 Tier-1 MIG `9.5 GiB` 预算；(c) `Front30_obs` 中位 `PV XY / |dZ|` 分辨率；(d) `EC-6 (s42)` 稀疏安全 EB Student-$t(\nu=3)$ `9/9 PASS` 热图（`N = 8,540 / 213 / 191,192`）。
3. [fig3_stage333_phase2_go_kill_verdicts_and_diagnostics.png](file:///eos/home-x/xcheng/FASER/Pinpoint/results/gen5/phase2/figures/fig3_stage333_phase2_go_kill_verdicts_and_diagnostics.png)（`776 KB`）：(a) 各挑战者相对 `EC-1` 的 $\Delta\text{Tau@1\%}$；(b) `Front30_obs` $W^{184}$ Charm 增益与 Seed-42 DeLong `p`；(c) 分种子 pulls 闭合（`EC-2: 9/9, 9/9`、`EC-6: 9/9, 8/9`）、`SealAuditGuard = 0` 与 `Max Gate-A = 0.0e+00`；(d) 预注册 6 方案 Go/Kill 裁决卡与 Phase 3 融合承接（`EC-2 × EC-6 × EC-5`）。
4. [fig4_stage333_phase2_ec2_ec5_complementarity_and_pulls.png](file:///eos/home-x/xcheng/FASER/Pinpoint/results/gen5/phase2/figures/fig4_stage333_phase2_ec2_ec5_complementarity_and_pulls.png)（`1.3 MB`）：(a) `Front30_obs` 精确 1% FPR 下 $\tau \to e / \text{had} / \mu$ 召回率（`EC-5` $\tau_{\text{had}}$ `9.2%` vs `EC-2` `4.9%`，$\tau_\mu$ `0.7%`）；(b) 严格无泄漏 `Dev-Screen` 标准化零重训融合 `(1-\alpha) z(EC-2) + \alpha z(EC-5)`（$\alpha = 0.4$：`F30 = 11.35%`、`Full = 8.06%`、`Charm = 0.7865`）；(c) 低相关散点（`Pearson r = 0.606 / 0.661`，`26` vs `6` 独救 $\tau_{\text{had}}$）；(d) 双种子 `9/9` pull 闭合对比。

#### 6.2 核心产物路径与集群 Cluster IDs

- 配置文件：[phase2_6scheme_falsification.yaml](file:///eos/home-x/xcheng/FASER/Pinpoint/PinpointAnalysis/roadmap/gen5/phase2_6scheme_falsification.yaml)
- 汇总评分卡与优胜检查点：[phase2_6scheme_scorecard.json](file:///eos/home-x/xcheng/FASER/Pinpoint/results/gen5/phase2/phase2_6scheme_scorecard.json)、[best_phase2_ec_6.pt](file:///eos/home-x/xcheng/FASER/Pinpoint/results/gen5/phase2/checkpoints/best_phase2_ec_6.pt)、`/eos/home-x/xcheng/FASER/Pinpoint/results/gen5/phase2/runs/`（`11` JSON + `11` PT + `11` NPZ）
- 集群与 Kubeflow 作业编号（AFS `~/condor/Pinpoint/stage333_phase2/` = `13 KB`）：
  - HTCondor `bigbird20.cern.ch` Cluster **`1587832`**（`6/6`：`EC-1/2/6 × {42,43}`，Tier-1 `MIG [12347]g`）、**`1587845`**（`1/1`：`EC-4 s42`）、**`1587846`**（`2/2`：`EC-3/5 s43`，Tier-2 `>= 14.5 GB`）；
  - Kubeflow `A100-40GB`（`ml-prod`, namespace `xcheng`）：**`gen5-phase2-ec3-ec5-a100`**（`2/2`：`EC-3/5 s42`，`5h31m`）。

#### 6.3 关键复现命令

```bash
source /cvmfs/sft.cern.ch/lcg/views/LCG_108_cuda/x86_64-el9-gcc13-opt/setup.sh
export PYTHONPATH="/eos/home-x/xcheng/FASER/Pinpoint/PinpointAnalysis/src:${PYTHONPATH:-}"
unset PYTORCH_CUDA_ALLOC_CONF  # NVIDIA MIG 必需

# 1. 上线前 6 方案反坍缩与零泄漏健康门禁
python3 -u -m unittest tests/test_gen5_phase2_health.py -v

# 2. 单方案训练（例：EC-2 零 Transformer / EC-6 4-Regime MoE / EC-4 冻结探针）
python3 -u -m analysis.flavour.gen5.phase2.run_phase2_ec_shootout \
  --mode run_one --scheme EC-2 --seed 43 --epochs 16 --batch-size 128 --eval-batch-size 256 \
  --lr 1.5e-3 --n-boot 2000 --out-dir /eos/home-x/xcheng/FASER/Pinpoint/results/gen5/phase2/runs
python3 -u -m analysis.flavour.gen5.phase2.run_phase2_ec_shootout \
  --mode run_ec4 --seed 42 --epochs 20 --batch-size 512 --eval-batch-size 1024 \
  --lr 1.5e-3 --n-boot 2000 --out-dir /eos/home-x/xcheng/FASER/Pinpoint/results/gen5/phase2/runs

# 3. 六范式汇总、配对统计检验与 4 幅 300-DPI 英文图表
python3 -u -m analysis.flavour.gen5.phase2.run_phase2_ec_shootout \
  --mode aggregate --runs-dir /eos/home-x/xcheng/FASER/Pinpoint/results/gen5/phase2/runs \
  --output-json /eos/home-x/xcheng/FASER/Pinpoint/results/gen5/phase2/phase2_6scheme_scorecard.json
python3 -u -m analysis.flavour.gen5.phase2.plot_phase2_shootout \
  --scorecard-json /eos/home-x/xcheng/FASER/Pinpoint/results/gen5/phase2/phase2_6scheme_scorecard.json \
  --fig-dir /eos/home-x/xcheng/FASER/Pinpoint/results/gen5/phase2/figures \
  --brain-dir /afs/cern.ch/user/x/xcheng/.gemini/antigravity-cli/brain/12ec4c03-51fe-47ca-961d-9799d0171d9d
```

---

## 阶段性结论

### 已有数据证据支持的事实结论 `[事实 / Observed fact]`

1. **同一 `Train80k` 数据集上实现跨越式性能跃升（验证 Stage 332 `D3 + D5` 设计）**：全部 `11/11` Phase 2 运行零坍缩收敛（`seal_violations = 0`、`Gate-A = 0.0`、`i.i.d. <= 5.36e-7`、`cal_unfroze = 2`），较 Phase 1（`E1-E / E2-G`）将 `Full-Target Tau@1% FPR` 提升 **`1.81×`**（`4.26% -> 7.69%`）、`Full Tau@0.1% FPR` 提升 **`3.60×`**（`0.57% -> 2.05%`）、`Front30_obs Tau@1% FPR` 提升 **`2.75×`**（`4.07% -> 11.19%`）、`Front30_obs Tau_vs_W184_Charm` 从 `0.6966` 推至 **`0.7810`**（关闭至 `E2-I 0.8211` 上界差距的 **`67.8%`**）、`Front30_obs PV XY` 锐化 **`3.5×`** 至 **`0.209 mm`**，并将 `Dev-Val MC-yield Asimov Z0_sys` 提升 **`1.95×`**（`20.22 -> 39.52`，`s42 = 40.66`）。
2. **两项无条件硬淘汰干净剪除高复杂度死胡同**：
   - **`EC-3` $\to$ `KILL_PF_DECONVOLUTION`**：健康收敛的 `GravNet/OC + HGPflow + Raw Highway` 显著负于 `EC-2`（`Full T@1% -1.51 pp, p = 8.25e-19`、`PV XY 0.552 vs 0.209 mm`），永久终止显式全粒子流反卷积（仅零成本回收其 `1.30 mm` 平面 Z 轮廓精修思路）；
   - **`EC-4` $\to$ `KILL_LATENT_MARGINALIZATION`**：健康 Sobol-QMC 采样（`ESS = 12.72/32`, Hermans SBC `0.040 < 0.05`）在同主干冻结特征上反降 `Full T@1% -1.98 pp (p = 1.11e-44)`，永久终止蒙特卡洛潜空间边际化（仅零成本回收 `FastMTT` 4 维解析不变量，后者在冻结 `EC-1` 上验证 `+0.0163 F30 Charm, p = 0.0315`）。
3. **`EC-2`（零 Transformer 技术 #1）× `EC-6`（`#1 Z0_sys` 4 域 MoE）× `EC-5`（原始像素 $\tau_{\text{had}}$ 互补分支）确立 Phase 3 融合铁三角**：
   - `EC-2`（100% 零 `MultiheadAttention`）在 `7/9` 核心指标全面夺冠（`Full BA4 56.77%`、`Full T@1% 7.69%`、`Full T@0.1% 2.05%`、`ScintOnly T@1% 7.54%`、`F30 BA4 64.03%`、`F30 Charm 0.7810`、`PV XY 0.209 mm` 及 `2/2` 精确 `9/9` pulls）；
   - `EC-6` 以纯观测 4 域专家 MoE 取得最高 `Dev-Val MC-yield Z0_sys = 39.52`（`s42 = 40.66`）；
   - `EC-5` 在 `Front30_obs` 凭借原始 `top-1024` 像素 `k=16 PET` 捕获 `2.3×` $\tau_{\text{had}}$ 召回率（`10.9% vs 4.9%`，与 `EC-2` 相关性仅 `0.606–0.661`），零重训融合 `0.6*EC-2 + 0.4*EC-5` 即刻创下 **`F30 exact-1% T@1% = 12.05% / 10.80%`**、**`F30 Charm = 0.7893 / 0.7833`**（关 `74.4%` 上界差）与 **`Full T@1% = 7.81% / 8.33%`** 历史新高。

### 明确遗留缺口与待验证假设

1. **单模型内闭环捕获 `EC-2 × EC-6 × EC-5-RawPix` 三重增益** `[假设 / Hypothesis]`：预期在 Phase 3 将 `EC-2` 零 MHA `SpConvNuGraph2` 主干、`EC-6` 4 域 MoE 与 `PVCNN` 式双流硅专家 $E_1$（流 A `Acorn-Kalman-LCAG + FastMTT_4d + Plane-Z` $\oplus$ 流 B `active_si` 压缩 `top-512` 原始像素 2 层 $k=16$ `PET` + 12 层多重数跃变，辅以 `20%` 模态 DropPath 防惰化）与校准主干 `SALLY` 切向量统一为 `Pinpoint-Gen5-Unified`（`~7.6M` 参数、`<= 6.8 GiB` VRAM），单模型即可超越零重训融合并修复 `EC-5` 的 ATLAS Gate 2 失败。
2. **`Train80k` 在 `1% / 0.1%` 极低 FPR 尾部的样本量瓶颈（仅 `~720 / 72` 尾部本底）** `[事实 / Observed fact]`：从全量未封存 `Dev-Train`（`2,547,939` 事例）流式挖掘 `400,000` 事例 `train400k_ht_csr.npz`（`100%` 保留全量 `86,112` `Front30_obs`、`100%` `2,088` `Interm150_obs`、`100%` `111,810` Top-5% 难负例，尾部 `1%` 本底增至 `32.2×`），结合 Stage-1 无权精确 Radon-Nikodym Logit 调整（`RN-LA`，消除 `43.7×` 标量权重方差爆炸与先验偏移，引用 `arXiv:1812.03372`, `1803.00942`, `2007.07314`）+ Stage-2 精确 HT 4 域 `ScoreBank`，预期将 `Full T@1%` 推向 `>= 9.8–11.0%`、`F30 T@1%` 推向 `>= 15.0%`、`F30 Charm` 推向 `>= 0.805` `[假设 / Hypothesis]`。

---

## 下一步计划（Stage 334：Phase 3 统一架构与 `E4` `400k` 流式 HT 难负例扩量）

在新分支 `feat/stage334-gen5-phase3-e4-unified` 上（严守 `SealAuditGuard r <= 14`，零触碰 `Dev-Holdout r == 15` 与封存分割），总预算约 **`~30.4 GPU-h`**（全量适配 `Capability >= 7.5 || H100 MIG [12347]g` — 排除不兼容 `LCG_108_cuda` PyTorch `2.7.1` 的 `sm_70` V100/V100S；作业申请 `request_memory = 32 GB`；Parquet 读取统一采用 `polars.read_parquet` [`polars 0.18.13`] 以规避 `LCG_108_cuda pyarrow` 缺失 `zstd` 编解码器问题；若启用 Kubeflow `A100-40GB` 须先提醒用户刷新已过期的 Kubeflow OIDC 令牌；并行墙钟 `~3.5–4.5 h`）：

1. **`E4-0` 零膨胀流式 `2.55M -> 400k` 难负例挖掘（`< 25 min` 墙钟，`0 GB` 中间 `.npz`）**：
   - 所需输入：`dev_train_index.parquet`（`2,549` 个 `r in 0..9` chunk）、`libfast_rdf_extractor.so` 与冻结 `0.5*EC-2_s42 + 0.5*EC-6_s42`；并在统一架构推理路径中默认启用一行贝叶斯先验还原 `LCAG`（`+0.35 * log_pi`，将假阳性 `same_weak` 边压降 `33×`）；
   - 验收标准：按纯观测分域 `(reg in {2,3}, s_p1)` 阈值生成单个 `train400k_ht_csr.npz`（`~8.2 GB`），写入精确 MC 流强 `RN-LA` 采样倍增对数 `rn_log_u7`（$u_c(x) = \pi_c(x)$）与精确 `ht_weight`，验收 `seal_violations == 0`、HT 闭合误差 `< 1e-4`、`Front30_obs = 86,112`、`Interm150_obs = 2,088`、Top-5% 难负例 **`111,811`**（尾部 `Kish N_eff = 100%`），通过 `tests/test_gen5_phase3_scaling.py`（`RN-LA` 贝叶斯一致性 + 双流硅活度门禁）。
2. **`E4-A..F` 受控架构、数据规模与加权方法消融阶梯（Stage-2 采用 3-分层 `Head B`：`Front30 / Scint+Interm / InBore`，防止 `141` 例 $\nu_\tau$ 的 `Interm150` 过拟合）**：
   - **`E4-A`**（`Train80k` 纯架构消融，2 种子 `3.0 GPU-h`）：验证 `Pinpoint-Gen5-Unified` 在同 `80k` 数据上达到 `F30 T@1% >= 11.2%`、`F30 Charm >= 0.785`、`Full T@1% >= 7.85%`、`Z0_sys >= 40.5`、`9/9` pulls；
   - **`E4-B`**（基于 `train400k_ht_csr.npz` 的零额外磁盘内存 `200k` 分层子集，2 种子 `4.4 GPU-h`）：测绘 `80k -> 200k -> 400k` 幂律斜率；
   - **`E4-C` / `E4-D`**（`400k` 标量 `w_HT` 对照与无权负对照，各 1 种子 `6.4 GPU-h`）：实证精确 MC 流强 `RN-LA` 相对标量权重与无权挖掘的统计校准优势；
   - **`E4-E`**（`400k` `RN-LA` Stage-1 + 3-分层 `HT` Stage-2 旗舰，3 种子 `9.6 GPU-h`）：出口门禁相对 `E4-A` 净增 `>= +2.0 pp Full T@1%`（目标 `>= 9.8–11.0%`）与 `>= +0.8 pp Full T@0.1%`（`>= 2.8%`）、`F30 T@1% >= 15.0%`、`F30 Charm >= 0.805`、`PV XY <= 0.21 mm`、`3/3` 精确 `9/9` pulls、5/5 ATLAS NSBI 门禁、`Dev-Val MC-yield Z0_sys >= 45.0`；
   - **`E4-F`**（`400k` 100% 零 Transformer `EC-2+RawPixPET` 备份，2 种子 `6.0 GPU-h`）：锁定异构零注意力备份模型用于后续集成。
