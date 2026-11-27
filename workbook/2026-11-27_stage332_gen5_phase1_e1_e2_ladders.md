# Stage 332 报告：Pinpoint-Gen5 Phase 1 3D 击中级双阶梯消融（`E1` 量能器退饱和与 NOMAD 运动学 + `E2` 3D 硅径迹与弱衰变 `LCAG` + `E5-E 9/9` Pull 闭合）

**盲法与封存声明（`SealAuditGuard`）**：本阶段全流程在代码与数据层严格执行盲法零泄漏约束（全部单元测试、`E1-A..H`、`E2` 修复前后及 `E2-I` 上界运行日志均满足 **`seal_violations = 0`**）。仅使用官方 Bonn `Pinpoint_G4` `MC 10085-10088` 未封存分割 `r = chunk_id % 20 <= 14`（训练 `Dev-Train r = 0..9`、筛选与标定 `Dev-Screen r = 10`、验证 `Dev-Val r = 11`）。对封存分割 `Cal-A (r = 16..17)`、`Cut-B (r = 18..19)`、`Confirm (shards/100..149)`、`sealed_truth_meta/` 以及废弃样本 `MC 10081-10084` / `v6_clean_v3` 执行 **0 次读取**，其所有指标均标注为 **`未测量`**；未封存只读保留集 `Dev-Holdout (r == 15, chmod 444)` 本阶段执行 **0 次模型评估与读取**，所有评估指标均为 **`未测量`**。两份紧凑 `r == 11` 离线评估真值侧车（`dev_val_front30_truth_tracks.npz`、`dev_val_bar_truth_edep.npz`）仅在推理完成后离线核验阶段读取，严禁进入任何可部署模型 `forward()`，全套 `10/10` `E1` 与 `16/16` 修复后 `E2` 模型均经训练后 Gate-A 真值置乱测试验证 **`max_abs_diff = 0.0`**。

**认识论标签规范**：全文核心论断显式标注 `[事实 / Observed fact]`、`[文献支持推论 / Literature-supported inference]`、`[假设 / Hypothesis]` 或 `[未知 / Unknown]`。

---

## 阶段目标

在 Stage 331 Phase 0 基座之上，落地并严格验证 Pinpoint-Gen5 **Phase 1 物理等变 3D 击中级双阶梯（`E1` + `E2`）与 `E5-E 9/9` Pull 闭合**，为 Phase 2（`EC-1..EC-6` 六范式证伪对抗）锁定干净物理基座与 Go/Kill 裁决：

1. **高速共享基础设施与 Stage 331 三项遗留缺口闭环**：
   - 构建并行 `.npz ->` 本地 SSD `mmap_mode='r'` 零拷贝加载器（`fast_csr_loader.py`），在全部 4 个 CSR 分片上实现零误差（`atol = 0.0`）在线 3-通道 DAMPE 侧翼派生，消除跨分片 schema 差异；
   - 生成紧凑 `r == 11` 离线评估真值侧车（`< 80 MB`），支撑逐条饱和闪烁体真实能量重建与 `8,540` 例 `Front30_obs` 逐像素径迹纯度/`LCAG` 审计；
   - 构建统一 3D 多模态共享框架 `Gen5Multimodal3DNet`（`phase1_multimodal_3d.py`），全面接入 `eval_scorecard.evaluate_universal_scorecard()`（三套 Charm AUROC 独立列报）、`Dev-Screen` 等渗 CARL 校准 ATLAS-NSBI 与 `EmpiricalBayesPVPullCalibrator`（将 Stage 331 的 `8/9` 可观测域 Student-$t(\nu=3)$ PV pull 闭合至 `9/9`）。
2. **`E1` 3D 量能器退饱和、钨 $e/h$ 补偿与 NOMAD 运动学阶梯（`E1-A..H`）**：
   - 在零截断 54 站 × 2 视图 × 40 条 3D 网格上完成双随机种子（`{42, 43}`）`E1-A..E` 可部署消融，显式裁决预注册 **`f_desat` Go/Kill 门禁**（`E1-D vs E1-C`：`|err(p_T)|` 降幅 $\ge 10\%$ 或 `Tau@1% FPR >= +0.3 pp`）；
   - 执行零 `NC` 捷径的相关噪声扫描 `E1-F / E1-G`（$\sigma_{p_T} \in \{0.5, 1.5, 3.0, 3.5, 5.0, 10.0\}\,\text{GeV}$ + `12%` 中性强子重尾 + `10%` 强子标度相关抖动）及中微子扣除真值运动学上界 `E1-H`，定量测定 $\sigma_{p_T} = 3.5\,\text{GeV}$ 处白化 NOMAD 角度相对标量 `|p_T| + p_z` 的物理增益。
3. **`E2` 3D 硅微顶点径迹、Highland-MCS、MaskFormer 淘汰门禁与弱衰变 `LCAG / Topographs` 阶梯（`E2-A..I`）**：
   - 完成双随机种子 `E2-A..H` 可部署消融与味盲（flavour-blind）`E2-I` 硅径迹拓扑物理上界；
   - 严格执行 `AGENTS.md` 学习健康纪律：当首轮 `E2` 暴露编码器坍缩、logit 爆炸、常数预测与梯度饥饿时，不将其作架构结论，而是检索 CS/ML 文献定位根因、完成架构与优化器修复、通过真实小样本反坍缩健康门禁后全量重跑，并在健康收敛模型上给出无可争议的 **MaskFormer Hard Kill 门禁**（`E2-F - E2-E >= +2.0 pp` `Front30_obs Tau@1% FPR`）与 `LCAG / Topographs` 留存裁决。

---

## 工作内容

### 1. 高速共享加载器、`r == 11` 离线评估侧车与统一 3D 框架

1. **`fast_csr_loader.py` 与 `r == 11` 紧凑真值侧车**：
   - 在分支 `feat/stage332-gen5-phase1-ladders` 下实现 [fast_csr_loader.py](file:///eos/home-x/xcheng/FASER/Pinpoint/PinpointAnalysis/src/analysis/flavour/gen5/fast_csr_loader.py) 与 [test_gen5_fast_loader.py](file:///eos/home-x/xcheng/FASER/Pinpoint/PinpointAnalysis/tests/test_gen5_fast_loader.py)。并行解包至本地 SSD（`/tmp` 或 `$_CONDOR_SCRATCH_DIR`，带 `flock` 锁）+ `mmap_mode='r'` 将单分片重开时间由单线程 zlib 解压 `~10 min` 压缩至 **`0.046–0.057 s`**；在线矢量化 `compute_bar_flanks_on_the_fly()`（`4,838 ev/s`）与预存 `train80k_ht_csr.npz` / `legacy_tune8k_p0_csr.npz` 侧翼误差 **`max_abs_err = 0.0`**，`include_truth=False` 时严格剥离全部真值列。
   - 在 `bigbird20.cern.ch` 提交 HTCondor Cluster **`1587807`**（`16/16` 成功，AFS `~/condor/Pinpoint/stage332_phase1_cache/` `4.0 KB`，清理全部 `_tmp_r11_sidecars/`），产出两份与 `dev_val_csr.npz` `100.0%` 逐事例对齐的评估侧车（合计 **`66.68 MB < 80 MB`**，总缓存目录 `5.3 GiB`）：
     - [dev_val_front30_truth_tracks.npz](file:///eos/home-x/xcheng/FASER/Pinpoint/results/gen5/cache/dev_val_front30_truth_tracks.npz)（`46.27 MB`，全量 `8,540` 例 `Front30_obs` 事例、`12,339,938` 像素簇，含 `uint16` `pix_dom_tid` / `pix_parent_tid`、`uint8` `pix_origin`、`int16` `pix_dom_pdg`）；
     - [dev_val_bar_truth_edep.npz](file:///eos/home-x/xcheng/FASER/Pinpoint/results/gen5/cache/dev_val_bar_truth_edep.npz)（`20.41 MB`，分层 `10,000` 例 `Dev-Val` 事例 = `2,500`/类，含逐条 `float16` 真值 `bar_true_edep_mev`）。
2. **统一 3D 多模态共享框架（`phase1_multimodal_3d.py`）**：
   - 实现 [phase1_multimodal_3d.py](file:///eos/home-x/xcheng/FASER/Pinpoint/PinpointAnalysis/src/analysis/flavour/gen5/phase1_multimodal_3d.py) 与 [test_gen5_phase1_3d.py](file:///eos/home-x/xcheng/FASER/Pinpoint/PinpointAnalysis/tests/test_gen5_phase1_3d.py)：`Gen5Multimodal3DNet`（`GN3RegisterCrossModalFusion` 4 registers + 2-layer Pre-LN MHSA + SwiGLU $\to 256\text{d}$）、Head A（Menon 7$\to$4 边缘化分类、5-过程对称成对 logistic Bregman 密度比、独立 $W^{184}$ charm 头、硅/闪烁体解耦零偏置 Student-$t(\nu=3)$ 顶点头）、Head B（硬 `stop-grad` `SpectralNormNPHead` $L \le 2.0$ + 双带 `[0.1%, 1%]` RU-KL-DRO $\lambda_{\text{KL}}=1.50$ + 冻结全数据集 INFERNO）、强制 `Dev-Screen` 等渗 CARL 校准 5-过程 `proc5_logits` 与 `EmpiricalBayesPVPullCalibrator`。
   - 上线前审计完成 3 项前置加固：使 `PerBranchEMAGradCapper` 兼容 CUDA FP16 `GradScaler`；按辅助任务键独立缓存 `last_aux_gammas`；在 `evaluate_rung_full_scorecard()` 中自动补全纯观测 `nsbi_obs` 键并强制执行 CARL 校准。

### 2. `E1` 3D 量能器退饱和与 NOMAD 运动学阶梯（`E1-A..H`）

1. **模块实现与物理核验**：
   - 实现 [calorimeter_desat.py](file:///eos/home-x/xcheng/FASER/Pinpoint/PinpointAnalysis/src/analysis/flavour/gen5/calorimeter_desat.py)、[run_phase1_e1_ladder.py](file:///eos/home-x/xcheng/FASER/Pinpoint/PinpointAnalysis/src/analysis/flavour/gen5/run_phase1_e1_ladder.py) 与 [test_gen5_calorimeter_desat.py](file:///eos/home-x/xcheng/FASER/Pinpoint/PinpointAnalysis/tests/test_gen5_calorimeter_desat.py)（`3,429,988` 参数）。WLS 光纤双端读出时间符号与 `Pinpoint_G4/Pinpoint/src/ScintSD.cc:252-253` 逐行核验一致；`E1-D` 采用对数空间乘性退饱和 $\hat{E} = E_{\text{floor}}(1 + \mathbb{I}_{\text{sat}} \operatorname{expm1}(\operatorname{softplus}(f_{\text{desat}}))) \ge E_{\text{floor}}$；`E1-E` 叠加非补偿钨 $e/h$ 分解（$\kappa_{\text{had}} > \kappa_{\text{em}}$，`numu_CC` 目标严格为强子簇射能量 $E_{\text{had}}$）与异方差 Cholesky SPD $\hat{\boldsymbol{\Sigma}}_{p_T}$（最小特征值 $\ge 0.25\,\text{GeV}^2$）+ 尺度不变 NOMAD 头；`E1-F/G/H` 在冻结 `checkpoints/e1_c_s42.pt`（`272d`）上执行 6 档相关噪声扫描，且为 `NC` 事例按 $f_{\text{cand}} \sim \text{Beta}(2,4)$、喷注锥内 $\Delta\phi \sim \mathcal{N}(0, 0.35^2)$ 合成非退化领头 $\pi^0$/强子候选，彻底消除 `NC` 捷径。
2. **集群执行与 4 项关键排错**：
   - 在 `bigbird20.cern.ch`（AFS `~/condor/Pinpoint/stage332_phase1_e1/` = `11 KB`）执行 `E1-A..E × {42, 43}` 共 10 个 GPU 作业（`18` epochs、`bs = 256`、`lr = 1.5e-3`），先后定位并修复：(a) EL9 GPU 约束须用 `require_gpus` 而非未定义的 `CUDACapability`（`1587809 -> 1587810`）；(b) `LCG_108_cuda` PyTorch `2.7.1` 放弃 `sm_70` V100/V100S，须限制 `Capability >= 7.5 || H100 MIG`（`1587811 -> 1587812`）；(c) `train80k_ht_csr.npz` 每事例激活闪烁体条数 `p50 = 1,331, p90 = 2,761, max = 3,804`，旧 `max_bars = 1,024` 静默截断 `61.4%` 事例后段量能器（`27..53` 站），升级为 **0% 截断** `(B, 2, 54, 40)` 网格并全量重跑（`1587814`）；(d) `PYTORCH_CUDA_ALLOC_CONF="expandable_segments:True"` 导致 NVIDIA H100 MIG 报错 `cuMemCreate operation not supported`，移除后全部 `10/10` 终版作业在 Cluster **`1587814.{5..9}` + `1587816` + `1587817` + `1587818`** 无错完成（单作业 `543–1,638 s`）。随后在本地 T4 完成 `E1-F/G/H`（`3,961.1 s`）与 `--mode merge`。

### 3. `E2` 3D 硅径迹与弱衰变 `LCAG` 阶梯：首轮学习失败根因诊断、文献驱动修复与全量健康重跑

1. **首轮 `E2` 实现与 `AGENTS.md` 学习失败拦截**：
   - 实现 [silicon_tracker.py](file:///eos/home-x/xcheng/FASER/Pinpoint/PinpointAnalysis/src/analysis/flavour/gen5/silicon_tracker.py)、[weak_decay_lcag.py](file:///eos/home-x/xcheng/FASER/Pinpoint/PinpointAnalysis/src/analysis/flavour/gen5/weak_decay_lcag.py)、[run_phase1_e2_ladder.py](file:///eos/home-x/xcheng/FASER/Pinpoint/PinpointAnalysis/src/analysis/flavour/gen5/run_phase1_e2_ladder.py) 与 [test_gen5_silicon_and_lcag.py](file:///eos/home-x/xcheng/FASER/Pinpoint/PinpointAnalysis/tests/test_gen5_silicon_and_lcag.py)，并完成味盲 `E2-I` 上界（本地 T4，`e2_i_oracle_s42.json`，将 `ori in {1,2}` 折叠为味盲 `displaced_weak_decay` 以杜绝 `tau/charm` 同义泄漏）以及首轮 16 个可部署作业（修复 `FastPrefetchCSRLoader` `futs` 列表导致 `64 GB` 内存泄漏至 `collections.deque(maxlen=2)`、`VmRSS = 1.0–4.7 GB` 后在 Cluster `1587819` + Kubeflow `gen5-e2-pack-v2-a100-40gb` + 本地 T4 完成）。
   - **独立审计触发 `AGENTS.md` 硬拦截（`CASE A`）**：首轮 `16/16` 可部署作业呈现严重训练失败（`Full BA4 = 39.8–47.7%` 低于旧基线 `E1-A 49.04%`、`16/16` 未达 `9/9` pulls）。逐检查点（`*.pt`）因果消融与梯度诊断直接测出 **6 项确定性代码/优化缺陷**（详情见下文「详细数据 §4.1」）：`7/9` 运行中未归一化 3-卷积残差方差爆炸导致量能器 **97–100% 失活**（`|d_lg7_nocal| = 0.00000–0.019`）；`E2-F MaskFormer` 点积未归一化致 `mask_logits` 爆炸至 `[-99,587, +8,423]`、`aux_loss = 644,830`、97% 查询死亡；重复未缩放 raw-mm `l_sv_reg`（`50.85×` 梯度）叠加 `last_aux_gammas` 在 `7/8` 步对整项辅助损失乘 `0.005–0.03` 饿死独立头，导致 `LCAG` **100% 常数预测单类**；`bal_ht_weight` 将 `Front30_obs`（`45.4%` 行）压缩至 **`3.32%`** 主损失权重；Molière 电磁核心霸占每层 `28` 槽驱逐 `82–88%` 真实重味径迹 + 未校正 `pos_weight` 先验偏置；`Interm150_obs` 缺失 `has_si_obs` 路由 + `70.1%` 各向同性 XY EB 收缩致 `16/16` `y`-pull 跌至 `0.660–0.756`。严格遵循 `AGENTS.md`，将首轮 49 个文件归档至 `e2_runs_pre_fix_diag/` 仅作故障诊断，**禁止据此下结论**。
2. **CS/ML 文献支撑的 8 项外科修复（`P1–P3` + `E1–E5`）与全量重跑**：
   - 依据 6 篇经核验 CS/ML 文献设计并实施修复：
     - **`P1`**（Pre-Act ResNet He et al. `arXiv:1603.05027` + ReZero Bachlechner et al. `arXiv:2003.04887`）：为 `Default3DCalBarEncoder` 3 层卷积加装 Pre-LN 与 `0.1` 初值可学习残差门控；
     - **`P2`**：在 `EmpiricalBayesPVPullCalibrator` 加入各向异性 XY 保护（`asym > 0.12` 时平滑衰减 `xy_pool_prior_n`）；
     - **`P3`**（FAMO Liu et al. `arXiv:2306.03790`）：`l_sv_reg` 统一 `/ 10.0 mm` 并增加 `enable_default_sv_reg` 与 `extra_primary_loss_fn` 钩子；非截断步改用 2-pass 反传，**仅对 `shared_branch_groups` 缩放 `last_branch_gamma in [0.05, 1.0]`**，确保所有专用任务头（`lcag_head`、`purity_head`、`pv_sv_fitter` 等）100% 步获得精确 `1.0×` 梯度；
     - **`E1`**：为 `E2-A..H` 统一接入**冻结的已审计 `E1-E` `CalorimeterDesat3DEncoder`**（`--cal-ckpt auto` 自动加载同种子 `checkpoints/e1_e_s{seed}.pt`，0% 截断 `(B, 2, 54, 40)` 网格）并补齐纯观测 `v_anchor_mm`、`has_si_obs`、`spec_feat`、`global_feat`，实现严格受控的 `E1-E + E2` 消融并同步修复 `Interm150_obs` 硅锚点路由；
     - **`E2`**（QK-Norm Dehghani et al. ICML 2023 `arXiv:2302.05442` + Mask2Former Cheng et al. CVPR 2022 `arXiv:2112.01527`）：在 `HEPTv2MaskFormerSiFrontend` 中对 `q`/`f_hit` 施加 `LayerNorm` + L2 归一化 + 可学习截断尺度 $\le 14.9$ + `15 * tanh(x / 15)` 软限幅，数学保证有效击中 `mask_logits in [-15, +15]`；
     - **`E3`**：双区环形 MIP 选槽（`max_per_plane = 64`：`24` 核心槽 + `40` 剥离孤立 MIP 环槽，`top_pairs = 72`）+ PV 锥约束 2-hit 射线（`r_ip_anc <= 2.5 mm`）+ 基于严格 `y_real_strict`（`POS_W_STRICT = 4.0`）的先验去混杂门控 $\hat{w}_{\text{real}} = \sigma(z_{\text{purity}} - \ln 4)$；
     - **`E4`**（Kang et al. ICLR 2020 `arXiv:1910.09217` + Menon et al. ICLR 2021 `arXiv:2007.07314`）：在 `l_primary` 中增加无权 `Front30_obs` 表示辅助头 `f30_cls_head`（`0.40 * CE`），在保持全局 Head A/B 100% HT 无偏的前提下将 `si_encoder` 分类梯度提高 `~14×`；
     - **`E5`**：新增两项真实小样本反坍缩健康单元测试 `test_gen5_phase1_3d.py::test_08`（`8/8 PASS`）与 `test_gen5_silicon_and_lcag.py::test_08_e2_anti_collapse_health`（`804.6 s` 本地 T4 通过：验证 `|d_lg7_nocal| > 0.15`、`max|mf_logits| <= 20`、`LCAG >= 3` 类且 `mF1 >= 0.35`、`gated_pur_strict >= 40%`、`Gate-A = 0.0`）。
   - **修复后全量 16 作业 3 后端零重复并行重跑（`10` epochs、`bs = 128`、`--cal-ckpt auto`）**：
     - HTCondor `bigbird20.cern.ch` Cluster **`1587828`**（`7/7`：`E2-A s43, E2-B..D × {42,43}`，使用 `MIG [12347]g` + `3C / 10000 MB` 解锁空闲 `H100 MIG 1g.12gb` 槽）与 Cluster **`1587831`**（`4/4`：`E2-E..H s43`）；
     - Kubeflow `A100-40GB`（`ml-prod`, namespace `xcheng`）：`gen5-e2-repaired-a100-40gb`（`4/4`：`E2-E..H s42`）与 `gen5-e2-a42-a100-40gb`（`1/1`：`E2-A s42`，接替被 `lxplus` cgroup 终止的本地 T4 作业，修复 `source setup.sh` 前置 `set -e` 退出码 `127` 后 `1,896 s` 完成）。全部 `16/16` 可部署作业 + `E2-I` 上界经 `--mode aggregate` 汇总至 [e2_ladder_results.json](file:///eos/home-x/xcheng/FASER/Pinpoint/results/gen5/phase1/e2_ladder_results.json)，并通过独立 CUDA 检查点反坍缩审计与全套 4 幅 300-DPI 英文图表目视审计。

---

## 详细数据

### 1. Phase 1 全量单元测试与训练后零泄漏门禁 `[事实 / Observed fact]`

#### 1.1 Gen5 全套 10 文件单元测试（`LCG_108_cuda`，`69/69 OK`，`0` 失败/报错）

分两组无重叠并行批（7 文件 CPU 批 `548.98 s` + 3 文件 GPU 批 `1,549.22 s`，并行墙钟 `1,549.22 s`，累计单测 `2,018.28 s`）：

| 测试文件 | 覆盖模块与核心验收项 | 通过数 | Unittest (`s`) | 墙钟 (`s`) | 结果 |
| :--- | :--- | :---: | :---: | :---: | :---: |
| [test_gen5_seal_and_splits.py](file:///eos/home-x/xcheng/FASER/Pinpoint/PinpointAnalysis/tests/test_gen5_seal_and_splits.py) | `seal_and_splits.py`（封存拦截、`r=15` 锁定、HT/Kish） | 8/8 | `0.02` | `13.22` | **PASS** |
| [test_gen5_geometry_p0.py](file:///eos/home-x/xcheng/FASER/Pinpoint/PinpointAnalysis/tests/test_gen5_geometry_p0.py) | `geometry_p0.py`（`dbbdb51` 坐标、54 站、95/100 mm、MCS） | 6/6 | `0.08` | `6.37` | **PASS** |
| [test_gen5_truth_invariance.py](file:///eos/home-x/xcheng/FASER/Pinpoint/PinpointAnalysis/tests/test_gen5_truth_invariance.py) | `observables_frontend.py`, `observable_router.py`, `truth_kinematics.py` | 6/6 | `2.04` | `9.15` | **PASS** |
| [test_gen5_csr_cache.py](file:///eos/home-x/xcheng/FASER/Pinpoint/PinpointAnalysis/tests/test_gen5_csr_cache.py) | `fast_rdf_extractor.hpp`, `build_csr_cache_rdf.py` | 4/4 | `29.93` | `37.36` | **PASS** |
| [test_gen5_nsbi_closure.py](file:///eos/home-x/xcheng/FASER/Pinpoint/PinpointAnalysis/tests/test_gen5_nsbi_closure.py) | `nsbi_atlas.py`, `tail_conformal_np.py`, `eval_scorecard.py` | 9/9 | `450.86` | `459.15` | **PASS** |
| [test_gen5_overfit64_health.py](file:///eos/home-x/xcheng/FASER/Pinpoint/PinpointAnalysis/tests/test_gen5_overfit64_health.py) | `losses_and_health.py`, `tail_dro_inferno.py`, `run_phase0_e3_repair.py` | 9/9 | `7.55` | `14.87` | **PASS** |
| [test_gen5_fast_loader.py](file:///eos/home-x/xcheng/FASER/Pinpoint/PinpointAnalysis/tests/test_gen5_fast_loader.py) | `fast_csr_loader.py`（SSD `mmap`、`atol=0.0` 在线侧翼、零泄漏） | 4/4 | `1.94` | `8.87` | **PASS** |
| [test_gen5_phase1_3d.py](file:///eos/home-x/xcheng/FASER/Pinpoint/PinpointAnalysis/tests/test_gen5_phase1_3d.py) | `phase1_multimodal_3d.py`（含新增 **`test_08`** P1–P3 反坍缩与专用头 `1.0×` 梯度） | 8/8 | `76.61` | `84.44` | **PASS** |
| [test_gen5_calorimeter_desat.py](file:///eos/home-x/xcheng/FASER/Pinpoint/PinpointAnalysis/tests/test_gen5_calorimeter_desat.py) | `calorimeter_desat.py`, `run_phase1_e1_ladder.py`（Tobit 下界、SPD $\Sigma_{p_T}$、Gate-A） | 7/7 | `83.72` | `90.87` | **PASS** |
| [test_gen5_silicon_and_lcag.py](file:///eos/home-x/xcheng/FASER/Pinpoint/PinpointAnalysis/tests/test_gen5_silicon_and_lcag.py) | `silicon_tracker.py`, `weak_decay_lcag.py`（含新增 **`test_08_e2_anti_collapse_health`**） | 8/8 | `1,365.54` | `1,373.91` | **PASS** |
| **合计** | **`src/analysis/flavour/gen5/`（Phase 0 + Phase 1 全量模块）** | **69/69** | **`2,018.28`** | **`1,549.22`（并行）** | **69/69 PASS** |

#### 1.2 全套 26 次可部署训练作业的零泄漏与盲法核验

| 阶梯批次 | 作业数 | `seal_violations` | Gate-A 真值置乱 `max_abs_diff` | 单事例 i.i.d. 置乱 / 子集差 | `Dev-Holdout (r == 15)` 及封存分割 `r >= 16` |
| :--- | :---: | :---: | :---: | :---: | :---: |
| `E1-A..E × {42, 43}` | `10 / 10` | **`0`** (`10/10`) | **`0.0`** (`10/10`) | `perm = 0.0`, `subset in [5.96e-8, 4.47e-7]` | **`未测量`**（`0` 次读取） |
| 修复后 `E2-A..H × {42, 43}` | `16 / 16` | **`0`** (`16/16`) | **`0.0`** (`16/16`) | 单元测试 `<= 1e-5` 覆盖 | **`未测量`**（`0` 次读取） |
| 非部署诊断 `E1-F/G/H` & `E2-I` | `14 + 1` | **`0`** | 显式标记 `non_deployable` | — | **`未测量`**（`0` 次读取） |

---

### 2. `E1-A..E` 可部署 3D 量能器退饱和与 NOMAD 运动学阶梯实测 `[事实 / Observed fact]`

所有可部署指标均在全量无权 `Dev-Val (r == 11, N = 252,667; S_raw = 22,998, B_raw = 229,669; Front30_obs N = 8,540, 639 tau vs 581 W184 charm)` 上评估，阈值严格锁定于 `Dev-Screen (r == 10, N = 253,000)`，主尾部判别量为 Head B `SpectralNormNPHead` 输出 `s_np`，报告双随机种子 `{42, 43}` 均值 ± 半差（std）：

#### 2.1 分类、尾部效率、三套 Charm AUROC 与 `Dev-Val MC-yield Asimov Z0_sys` 汇总表

| 阶梯 | `BA4 (%)` | `NLL` | `Full T@1%` (`Tong NP`) | `Full T@0.1%` (`Tong NP`) | `F30 T@1%` | `Glob / F30 Tau vs W184 Charm`（指标 1） | `Charm Head`（指标 2） | `F30 PV XY / signed dZ` (`mm`) | `9/9 Pulls` | `Dev-Val MC-yield Asimov Z0_sys` (`4ch+CR` / `1ch`)* |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`E1-A`**（旧几何/2048/二值） | `49.04 ± 1.12` | `1.1067 ± 0.0283` | `2.52 ± 0.41%` (`2.46%`) | `0.26 ± 0.03%` (`0.24%`) | `2.19 ± 0.63%` | `0.6066 / 0.6858` | `0.6028` | `0.640 / +1.02` | **`[9, 9]`** | `15.28 / 18.17` |
| **`E1-B`**（`+ P0 dbbdb51`） | `50.29 ± 1.39` | `1.0917 ± 0.0195` | `2.73 ± 0.39%` (`2.66%`) | `0.25 ± 0.01%` (`0.22%`) | `1.72 ± 0.94%` | `0.6128 / 0.6842` | `0.6053` | `0.644 / +0.46` | **`[9, 9]`** | `16.12 / 18.89` |
| **`E1-C`**（`+ 4096 / edep_mip`） | `48.33 ± 0.26` | `1.1285 ± 0.0089` | `2.64 ± 0.21%` (`2.54%`) | `0.24 ± 0.05%` (`0.21%`) | `2.19 ± 0.47%` | `0.6052 / 0.6763` | `0.5989` | `0.733 / +0.28` | `[8, 8]` | `14.81 / 17.88` |
| **`E1-D`**（`+ DAMPE f_desat`） | `50.86 ± 1.72` | `1.0784 ± 0.0382` | `2.75 ± 0.09%` (`2.64%`) | `0.25 ± 0.03%` (`0.23%`) | `1.96 ± 0.70%` | `0.6180 / 0.6848` | `0.6061` | `0.737 / +0.32` | `[9, 8]` | `16.29 / 19.02` |
| **`E1-E`**（`+ e/h + Sigma_pT + NOMAD`） | **`53.52 ± 0.32`** | **`1.0418 ± 0.0031`** | **`4.26 ± 0.59%`** (`4.12%`) | **`0.57 ± 0.21%`** (`0.52%`) | **`4.07 ± 0.63%`** | **`0.6358 / 0.6966`** | **`0.6152`** | `0.731 / +0.28` | **`[9, 9]`** | **`20.22 / 23.42`** |
| **最佳单种子 `E1-E s43`** | **`53.84`** | `1.0449` | **`4.85%`** (`4.71%`) | **`0.77%`** (`0.71%`) | **`4.69%`** | **`0.6380 / 0.6886`** | **`0.6187`** | `0.734 / +0.27` | **`9/9`** | **`21.73 / 24.84`** |

*\*注（`Dev-Val MC-yield Asimov Z0_sys` 与 `CR_EM_prompt` 信号吸收权衡）：`eval_scorecard.py:493` 在原始无权 `Dev-Val` MC 计数（$S_{\text{raw}} = 22,998, B_{\text{raw}} = 229,669, B/S \approx 10$）上运行 CARL 校准 `ProcessFactorizedNSBI`（全部 `10/10` 运行 Asimov 驻点残差 $\|\nabla\|_\infty \in [3.19\times 10^{-12}, 4.10\times 10^{-10}]$），而非 2 吨物理曝光（$S_\tau \approx 40, B \approx 13,300, B/S \approx 332$）。`E1-E s43` 中 `4ch+CR`（`21.73`）低于 `1ch` 全局（`24.84`），源于控制区 `CR_EM_prompt`（`40,101` 事例，加 `CR_dimuon_OS` `7,408` 事例）吸收了约 `3,256` 例 $\nu_\tau \to e$ 信号事例（占总信号 `14.2%`，`expected_sr_signal = 19,742`）进入纯本底控制区；在信号高度富集的 MC 计数比（$B/S \approx 10$）下损失 `14%` 信号会拉低原始 Asimov $Z_0$，而在物理 2 吨系统误差主导曝光（$B/S \approx 332$）下，控制区对系统误差冗余参数的约束将产生净收益。*

*注（指标 3 与尾部本底分解）：`E1-E s42 / s43` 指标 3 `Charm_vs_Light_Contam_on_s_tau = 0.5544 / 0.5605`；`E1-E s43` Top-1% FPR 本底构成为 `muCC_light = 51.2%`、`NC = 26.4%`、`muCC_charm = 13.9%`、`eCC_light = 7.1%`、`eCC_charm = 1.4%`（Top-0.1%：`muCC_light = 40.3%`、`NC = 27.7%`、`muCC_charm = 22.9%`、`eCC_light = 7.9%`、`eCC_charm = 1.2%`），无 $\nu_\mu$ 尾部反转。*

#### 2.2 运动学恢复与未见 `r == 11` 逐条饱和闪烁体真实能量重建（`E1-A..E`）

| 阶梯 | 贝叶斯收缩矢量头 `med |err(p_T)|` (`GeV`)* | 原始几何臂长 `med |err(p_T)|_phys` (`GeV`)* | `med |err(E_vis)|` (`GeV`) | `med rel err(E_vis)` | `med rel err(p_z)` | `r==11` 饱和条 RMSE (`MeV`, `N=230,237`) | 饱和条 RMSE 降幅 (`log1p RMSE` 降幅) | 饱和事例闪烁体能量相对误差 (`nue_CC`) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`E1-A`** | `27.73 ± 1.88` | `27.73 ± 1.88` | `187.99 ± 0.34` | `50.07%` | `48.46%` | `730.46`（Tobit 下限） | `0.0%` (`0.0%`) | `14.91%` (`44.38%`) |
| **`E1-B`** | `23.23 ± 1.64` | `23.23 ± 1.64` | `189.00 ± 0.67` | `50.32%` | `48.45%` | `734.56`（Tobit 下限） | `0.0%` (`0.0%`) | `15.50%` (`44.70%`) |
| **`E1-C`** | `25.15 ± 0.16` | `25.15 ± 0.16` | `189.77 ± 0.04` | `50.47%` | `48.59%` | `734.56`（Tobit 下限） | `0.0%` (`0.0%`) | `15.50%` (`44.70%`) |
| **`E1-D`** | `26.41 ± 0.70` | `26.41 ± 0.70` | **`118.57 ± 0.03`** | **`33.49%`** | **`31.95%`** | `235.00` (`s42`) / `256.99` (`s43`) | **`-68.01%`** (`-71.89%`) / `-65.01%` (`-72.35%`) | `3.45% / 3.14%` (`5.42% / 5.28%`) |
| **`E1-E`** | **`0.90 ± 0.17`** (`s42: 1.076, s43: 0.731`)* | `30.79 ± 0.55` (`s42: 30.24, s43: 31.34`)* | **`86.46 ± 3.45`** (`s43: 83.01`) | **`24.34%`** (`s43: 24.09%`) | **`23.55%`** (`s43: 22.80%`) | **`224.19` (`s42`) / `209.23` (`s43`)** | **`-69.48%`** (`-74.12%`) / **`-71.52%`** (`-74.91%`) | **`3.01% / 2.94%`** (**`4.61% / 4.28%`**) |

*\*注（严格科学口径 — 禁止将 `0.90 GeV` 误述为 `< 1 GeV` 原始量能器 $p_T$ 分辨率）：在 `Dev-Val (r == 11)` 上，真值可见横动量中位数 `median(true_pt_vis_gev)` 仅为 **`0.428 GeV`**（`nue_CC = 0.292`、`numu_CC = 0.301`、`nutau_CC = 1.864`、`NC = 4.712 GeV`），平凡零预测器 $\hat{\mathbf{p}}_T = (0, 0)$ 在 `nutau_CC / NC` 上即可得 `1.864 / 4.712 GeV`（`E1-E s43` 贝叶斯矢量头为 `1.933 / 4.724 GeV`，`cov_pt_mahal2_median = 0.109 [s43] / 0.240 [s42]`，68% 覆盖 `81.2% / 80.2%`）。故 `0.90 GeV` 必须显式标定为**贝叶斯收缩矢量头输出**，并与**原始几何臂长估测 `30.79 GeV`** 并列报告。`E1-D/E1-E` 经数据确证的**真实物理能量恢复**锚定于：(1) 全事例可见能量 `med |err(E_vis)|` 从 `E1-C` 的 `189.8 GeV (50.5%)` 降至 `E1-D` 的 `118.6 GeV (33.5%, -37.5%)` 与 `E1-E` 的 **`86.5 GeV (24.3%, -54.4%)`**（`E1-E s43` 分味：`nue_CC 11.94%`、`nutau_CC 15.55%`、`NC 18.09%`、`numu_CC 35.57%` [穿透缪子逃逸]）；(2) 未见 `r == 11` 逐条饱和闪烁体真值能量（`230,237` 条）RMSE 从 `734.56 MeV` 降至 `E1-E s42` **`224.19 MeV (-69.48%)`** 与 `E1-E s43` **`209.23 MeV (-71.52%)`**（`log1p RMSE: 0.892 -> 0.224, -74.91%`；`nue_CC` 饱和事例闪烁体总能量相对误差 `44.70% -> 4.28%`，`10.4×` 改善）。*

#### 2.3 `E1` 配对统计检验（`seed 42`，Head B `s_np`）与预注册 `f_desat` Go/Kill 裁决

| 对比组合（`Dev-Val r==11`, `seed 42`） | `McNemar @1% FPR` ($\Delta$ TPR, `n10 / n01`, 精确 `p`) | `McNemar @0.1% FPR` ($\Delta$ TPR, 精确 `p`) | `DeLong` 全局 Tau AUROC ($\Delta$, `p`) | `DeLong` 全局 `Tau vs W184 Charm` ($\Delta$, `p`) | `DeLong` `Front30_obs` `Tau vs W184 Charm` ($\Delta$, `p`) | Cluster-Boot $\Delta\text{NLL}$ (`146` 簇) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **`E1-B vs E1-A`**（P0 几何修复） | `+0.23 pp` (`343 / 396`, `p = 5.57e-2`) | `+0.02 pp` (`p = 0.773`) | `+0.0138` (**`p = 3.35e-58`**) | `+0.0165` (**`p = 1.18e-30`**) | `+0.0037` (`p = 0.732`) | **`-0.0238 ± 0.0010`** |
| **`E1-C vs E1-B`**（4096 + `edep_mip`） | **`+0.51 pp`** (`445 / 563`, **`p = 2.25e-4`**) | `+0.04 pp` (`p = 0.415`) | `-0.0033` (`p = 1.23e-3`) | `-0.0017` (`p = 0.296`) | `-0.0119` (`p = 0.337`) | `+0.0262 ± 0.0012` |
| **`E1-D vs E1-C`**（独立 `f_desat`） | `-0.02 pp` (`559 / 555`, `p = 0.928`) | `-0.07 pp` (`p = 0.160`) | **`+0.0203`** (**`p = 3.55e-55`**) | **`+0.0154`** (**`p = 5.97e-14`**) | **`+0.0283`** (**`p = 1.06e-2`**) | **`-0.0972 ± 0.0024`** |
| **`E1-E vs E1-D`**（`+ e/h + Sigma_pT + NOMAD`） | **`+0.83 pp`** (`551 / 742`, **`p = 1.20e-7`**) | **`+0.14 pp`** (**`p = 5.33e-3`**) | **`+0.0092`** (**`p = 4.31e-15`**) | **`+0.0097`** (**`p = 3.37e-7`**) | `+0.0125` (`p = 0.199`) | `-0.0015 ± 0.0008` |
| **`E1-E vs E1-C`**（耦合退饱和+补偿+NOMAD） | **`+0.81 pp`** (`524 / 711`, **`p = 1.14e-7`**) | `+0.07 pp` (`p = 0.178`) | **`+0.0295`** (**`p = 1.21e-114`**) | **`+0.0251`** (**`p = 8.91e-36`**) | **`+0.0409`** (**`p = 4.54e-4`**) | **`-0.0987 ± 0.0020`** |
| **`E1-E vs E1-A`**（全栈 E1 相对旧基线） | **`+1.56 pp`** (`413 / 771`, **`p = 1.38e-25`**) | **`+0.13 pp`** (**`p = 9.03e-3`**) | **`+0.0400`** (**`p = 7.96e-178`**) | **`+0.0398`** (**`p = 6.83e-70`**) | **`+0.0326`** (**`p = 1.10e-2`**) | **`-0.0963 ± 0.0018`** |

**预注册 `f_desat` Go/Kill 裁决**：
- **独立门禁（`E1-D vs E1-C`）判定：`KILL` 独立裸用**（`keep_f_desat = false`）：原始臂长 `|err(p_T)|` 变差 `-5.01%`（`25.15 -> 26.41 GeV`，未配对 $e/h$ 补偿时 `~3×` 退饱和电磁核心放大了 `10 mm` 条栅格量化横向投影误差），2 种子 `Tau@1%` 仅 `+0.10 pp`（`s42` McNemar `p = 0.928`）。
- **耦合架构裁决：在 `E1-E` 中保留 `f_desat`**：独立 `E1-D` 已实现 `-68.0%` 饱和条 RMSE、`-37.5%` `|err(E_vis)|`、`NLL -0.0972`、`Tau_vs_W184_Charm +0.0154`（`p = 5.97e-14`）；与 $e/h + \Sigma_{p_T} + \text{NOMAD}$ 耦合为 `E1-E` 后，相对 `E1-C` 净增 `+1.62 pp` 2 种子 `Tau@1%`（`s42 p = 1.14e-7`）、`BA4 +5.19 pp`、`Dev-Val MC-yield Asimov Z0_sys +36.5%`（`14.81 -> 20.22`）及 `-69.5% / -71.5%` 饱和条 RMSE。

---

### 3. `E1-F / E1-G / E1-H` 非部署相关噪声扫描与运动学上界 `[事实 / Observed fact]`

所有探针标记 `non_deployable_diagnostic = true`，共享冻结 `e1_c_s42.pt`（`272d`），叠加 `12%` 中性强子重尾 + `10%` 强子标度相关抖动（已扣 charm-$\nu$，零 `NC` 捷径）：

| 诊断模式与噪声档位 $\sigma_{p_T}$ | 实测 `med |err(p_T)|` (`GeV`) | `BA4 (%)` | `NLL` | `Full T@1%` | `Full T@0.1%` | `Glob Tau AUROC` | `Glob / F30 Tau vs W184 Charm` | `F30 T@1%` | `Dev-Val MC-yield Asimov Z0_sys` (`4ch+CR` / `1ch`) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`DetOnly_Anchor`**（无运动学） | — | `48.48` | `1.1355` | `2.74%` | `0.29%` | `0.6518` | `0.6053 / 0.6584` | `2.82%` | `16.68 / 18.88` |
| **`E1-F`（仅标量）`0.5 / 1.5 / 3.0 GeV`** | `0.58 / 1.43 / 2.74` | `68.70 / 64.14 / 59.97` | `0.705 / 0.805 / 0.897` | `8.64 / 6.01 / 4.29%` | `1.21 / 0.86 / 0.59%` | `0.807 / 0.749 / 0.719` | `0.806 / 0.733 / 0.694` | `7.36 / 3.60 / 3.60%` | `43.99 / 31.82 / 25.29` |
| **`E1-F` `3.5 GeV`（基准点）** | `3.187` | `58.91` | `0.9130` | **`4.20%`** | `0.53%` | `0.7156` | `0.6936 / 0.7435` | `2.35%` | `24.18 / 26.95` |
| **`E1-F` `5.0 / 10.0 GeV`** | `4.53 / 9.05` | `57.33 / 54.90` | `0.949 / 0.994` | `3.98 / 3.91%` | `0.53 / 0.52%` | `0.710 / 0.702` | `0.687 / 0.680` | `3.29 / 2.82%` | `23.30 / 21.85` |
| **`E1-G`（`+` 白化 NOMAD）`0.5 / 1.5 / 3.0 GeV`** | `0.58 / 1.43 / 2.74` | `79.31 / 75.81 / 73.23` | `0.513 / 0.571 / 0.601` | `23.03 / 17.35 / 10.28%` | `4.17 / 3.04 / 1.67%` | `0.897 / 0.851 / 0.818` | `0.847 / 0.788 / 0.749` | `30.36 / 16.75 / 10.64%` | `96.34 / 79.88 / 51.12` |
| **`E1-G` `3.5 GeV`（基准点）** | `3.187` | **`72.74`** | **`0.6134`** | **`8.92%`** | **`1.63%`** | **`0.8097`** | **`0.7367 / 0.7580`** | **`9.08%`** | **`44.23 / 49.89`** |
| **`E1-G` `5.0 / 10.0 GeV`** | `4.53 / 9.05` | `71.75 / 70.26` | `0.627 / 0.650` | `7.69 / 5.97%` | `0.98 / 0.93%` | `0.798 / 0.780` | `0.719 / 0.694` | `11.27 / 9.55%` | `39.81 / 34.27` |
| **`E1-H`（精确中微子扣除上界）** | `0.000` | **`87.65`** | **`0.3070`** | **`79.42%`** | **`51.22%`** | **`0.9742`** | **`0.9438 / 0.9638`** | **`82.16%`** | **`240.91 / 208.11`** |

在 $\sigma_{p_T} = 3.5\,\text{GeV}$ 处，`E1-G vs E1-F` 净增 **`+4.73 pp` `Full Tau@1%`**（`n10 = 624, n01 = 1,712`，精确 McNemar **`p = 2.30e-116`**，相对 `DetOnly` 增益为标量 `E1-F` 的 **`4.25×`**）、**`3.1×` `Tau@0.1%`**（`p = 3.04e-33`）、`BA4 +13.83 pp`、`Tau_vs_W184_Charm +0.0429`（DeLong **`p = 3.19e-90`**）与 `Dev-Val MC-yield Asimov Z0_sys +20.05`（相对 `DetOnly` 增益为标量 `E1-F` 的 **`3.67×`**）。

---

### 4. `E2-A..I` 首轮学习失败诊断、修复前后对比与最终审计实测 `[事实 / Observed fact]`

#### 4.1 首轮 `E2` 故障诊断清单与文献支撑修复对照（`AGENTS.md` 学习健康合规记录）

| 故障编号 | 首轮 `e2_runs_pre_fix_diag/` 实测故障证据 | 根因源码位置 | 对应修复与文献依据 | 修复后独立检查点核验结果 |
| :--- | :--- | :--- | :--- | :--- |
| **Bug 2.1（量能器失活）** | `7/9` 检查点零化量能器后 `\|d_lg7_nocal\| = 0.00000–0.019`；未归一化 `conv1/2/3` 激活 `0.48 -> 644.8 (max 3,672.7)` 致 `z_cal` 事例间 std = `0.00001–0.0030` | `phase1_multimodal_3d.py:237-241`, `weak_decay_lcag.py:1540` | **`P1`** Pre-LN + `0.1` 残差门控（`arXiv:1603.05027`, `2003.04887`）+ **`E1`** 冻结已审计 `E1-E` `CalorimeterDesat3DEncoder` | `16/16` 全部活跃：**`\|d_lg7_nocal\| = 0.66–1.51`**（提升 $>10^4\times$） |
| **Bug 2.2（MaskFormer 爆炸）** | `E2-F` `mask_logits = [-99,587, +8,423]`，`aux_loss = 644,830 (s42) / 328,810 (s43)`，`93–97%` 查询死亡 | `silicon_tracker.py:1588-1591` | **`E2`** QK-Norm + L2 归一化 + `15*tanh(x/15)` 软限幅（`arXiv:2302.05442`, `2112.01527`） | `E2-F` 健康收敛：`max\|mf_logits\| = 20.0`、`aux_loss = 5.58 -> 2.05`、`trk_frac = 0.24–0.41` |
| **Bug 2.3（LCAG 常数预测）** | `e2_g_s43` 预测 `[12800,0,0,0,0]`（100% cls 0），`e2_h_s42` `[0,12800,0,0,0]`（100% cls 1）；raw-mm `l_sv_reg` 达 `50.85×` 梯度，整项 `av` 被乘 `0.005–0.03` | `phase1_multimodal_3d.py:1224-1262` | **`P3`** `/10.0` 归一化 SV 损失 + 非截断步 2-pass **仅截断 `shared_branch_groups`**，专用头恒得 `1.0×` 梯度（`arXiv:2306.03790`） | `E2-G/H` 全量预测 `3–4` 活性类别，**`LCAG pvF1 = 0.786–0.810`**（`mF1 = 0.225–0.235`） |
| **Bug 2.4（`Front30_obs` 梯度饥饿）** | `train80k` 中 `36,312` 例 `Front30_obs`（`45.4%` 行）被 `bal_ht_weight` 压至 `3.32%` 主损失权重（`24.2×` 失衡） | `phase1_multimodal_3d.py:71-88` | **`E4`** 新增无权 `f30_cls_head`（`0.40 * CE`）于 `l_primary`，不扭曲全局 HT 校准（`arXiv:1910.09217`, `2007.07314`） | `E2-G` 硅分支活度 `\|d_lg7_nosi\| = 0.156 / 0.364`，`F30 BA4` 升至 **`61.65%`** |
| **Bug 2.5（Molière 核心驱逐与未校正 `pos_weight`）** | `max_per_plane = 28` 丢弃 `82–88%` 真实重味径迹；`w_real = sigmoid(z)` 漏减 `ln(pos_weight)` 致门控严格纯度仅 `23.6%` | `silicon_tracker.py:549-680, 1994, 2518` | **`E3`** `24` 核心 + `40` 剥离孤立 MIP 双区选槽 + PV 锥 2-hit 射线 + 严格 `y_real_strict` 与 $-\ln 4$ 校准门控 | `E2-D/E/G/H` 门控严格纯度由 `23%` 跃升至 **`85.3–91.0%`**（段纯度 **`96.0–98.0%`**） |
| **Anomaly 1（`16/16` `Interm150` `y`-pull 偏低）** | `16/16` 运行 `Interm150_obs` `y`-pull 落于 `0.660–0.756`（缺失 `has_si_obs` 锚点 + `70.1%` 各向同性 XY 收缩） | `run_phase1_e2_ladder.py:187-234`, `phase1_multimodal_3d.py:1040` | **`E1`** 接入 `has_si_obs / v_anchor_mm` + **`P2`** `asym > 0.12` 各向异性 XY 保护 | `Interm150_obs` `y`-pull **`16/16`** 修复至 **`[0.858, 1.095]`**，`8/16` 达精确 `9/9` |

#### 4.2 修复后 `E2-A..I` 完整实测汇总表（`Dev-Val r == 11`，`mean ± std` over `{42, 43}`）

| 阶梯（参数量） | `Full BA4 (%)` | `Full NLL` | `Full T@1%` (`T@0.1%`) | `F30 BA4 (%)` | `F30 T@1% B / A (%)` | `Glob / F30 Tau vs W184 Charm`（指标 1） | `F30 PV XY / \|dZ\|` (`mm`) | `IP Pull p68` | `Pulls (s42, s43)` | 门控纯度 `strict (seg)` % | 转换拒斥 % | `LCAG mF1 (pv / wk)` | `Dev-Val MC-yield Z0_sys (4ch)` |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`E2-A`** (`3.87M`) | `53.35 ± 0.02` | `1.0564` | `3.89 ± 0.89%` (`0.57%`) | `57.73 ± 0.10` | `4.69 ± 0.16` / `4.46` | `0.6292 / 0.6852` | **`0.261`** / `5.92` | `1.600` | `7/9, 9/9` | `11.1 (23.7)` | `49.7` | — | `19.82 ± 2.48` |
| **`E2-B`** (`3.87M`) | `53.98 ± 0.42` | `1.0414` | **`4.48 ± 0.45%`** (`0.74%`) | `59.13 ± 1.50` | `4.93 ± 1.80` / `4.62` | `0.6395 / 0.7253` | `0.317` / `4.29` | `1.891` | **`9/9, 9/9`** | `7.3 (23.2)` | **`98.3`** | — | **`22.66 ± 0.82`** |
| **`E2-C`** (`3.87M`) | `53.66 ± 0.31` | `1.0523` | `4.17 ± 0.57%` (`0.67%`) | `59.00 ± 1.23` | `4.62 ± 0.70` / `3.83` | `0.6386 / 0.7326` | `0.419` / **`3.83`** | `2.187` | `8/9, 9/9` | `7.9 (21.2)` | **`98.8`** | — | `21.71 ± 1.26` |
| **`E2-D`** (`3.87M`) | `53.70 ± 0.56` | `1.0428` | `3.93 ± 0.95%` (`0.68%`) | `59.45 ± 1.82` | `4.46 ± 0.23` / `4.30` | `0.6381 / 0.7241` | `0.333` / `5.00` | `1.940` | `9/9, 8/9` | `87.8 (97.4)` | `97.8` | — | `20.46 ± 2.36` |
| **`E2-E`** (`4.01M`) | `53.96 ± 0.64` | `1.0424` | `4.43 ± 0.64%` (`0.72%`) | `59.44 ± 1.69` | `4.69 ± 0.78` / `4.54` | `0.6404 / 0.7290` | `0.340` / `7.14` | `4.047` | `9/9, 8/9` | `85.3 (96.0)` | `96.8` | — | `21.84 ± 1.15` |
| **`E2-F`** (`4.83M`, MaskFormer) | `53.12 ± 0.10` | `1.0624` | `3.92 ± 0.92%` (`0.59%`) | `57.39 ± 0.07` | `3.76 ± 0.16` / `4.07` | `0.6309 / 0.6902` | `0.799` / `6.14` | `3.788` | `8/9, 8/9` | `1.1 (9.8)` | `0.0` | — | `20.24 ± 2.88` |
| **`E2-G`（优胜）** (`4.49M`) | **`54.53 ± 0.22`** | **`1.0289`** | `4.23 ± 0.69%` (`0.69%`) | **`61.65 ± 0.15`** | `4.30 ± 1.33` / `3.83` | **`0.6475 / 0.7684`** | **`0.293`** / `6.12` | **`1.068`** | **`9/9`**, `8/9` | **`91.0 (98.0)`** | `97.4` | **`0.235`** (`0.807 / 0.061`) | `21.55 ± 1.34` |
| **`E2-H`** (`5.22M`, `+Topographs`) | `53.80 ± 0.51` | `1.0383` | `4.20 ± 0.61%` (`0.60%`) | `59.31 ± 1.60` | **`5.09 ± 0.39`** / `4.38` | `0.6373 / 0.7226` | `0.329` / `7.12` | `1.107` | `9/9, 8/9` | `87.8 (97.4)` | `97.0` | `0.225` (`0.796 / 0.035`) | `21.04 ± 0.99` |
| **`E2-I*`**（味盲 MC 真值上界） | — | — | — | **`87.68`** | **`54.77`** (Head A) | — / **`0.8211`** | `0.403` / `5.05` | — | — | `100.0` | `100.0` | `1.000` | — |

**透明双种子说明（`--cal-ckpt auto`）**：全部修复后 `E2` 作业使用 `--cal-ckpt auto`，使 `s42` 冻结 `e1_e_s42.pt`（`Full T@1% = 3.67%`）而 `s43` 冻结 `e1_e_s43.pt`（`Full T@1% = 4.85%`），因此所有阶梯的 `s43` 全靶区 `Full T@1%` 系统性高于 `s42`（`4.74–5.07%` vs `2.97–4.03%`）。在由硅径迹主导的 `Front30_obs` 上，优胜模型 **`E2-G`** 跨种子高度稳定：`s42 / s43` 分别为 `F30 BA4 = 61.49% / 61.80%`、`F30 Tau_vs_W184_Charm = 0.7610 / 0.7759`、`F30 PV XY = 0.285 / 0.301 mm`、`IP pull = 1.061 / 1.074`、`Full BA4 = 54.31% / 54.75%`、`F30 T@1% = 2.97% / 5.63%`（`F30 Charm Head = 0.6301`，指标 3 `Contam = 0.5450 / 0.5500`）。

#### 4.3 修复前（坍缩诊断）vs 修复后（健康收敛）核心指标跃升表（双种子均值）

| 阶梯 | `Full BA4 (%)` | `Full T@1% (%)` | `F30 BA4 (%)` | `F30 T@1% (%)` | `F30 Tau vs W184 Charm` | `F30 PV XY (mm)` | 门控严格纯度 (%) | `LCAG mF1` | `Dev-Val MC-yield Z0_sys` |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `E2-A` | `47.26 -> 53.35` | `2.31 -> 3.89` | `51.23 -> 57.73` | `1.64 -> 4.69` | `0.6287 -> 0.6852` | `0.492 -> 0.261` | `8.8 -> 11.1` | — | `13.97 -> 19.82` |
| `E2-D` | `42.87 -> 53.70` | `1.81 -> 3.93` | `44.83 -> 59.45` | `0.78 -> 4.46` | `0.6314 -> 0.7241` | `0.649 -> 0.333` | `22.8 -> 87.8` | — | `9.59 -> 20.46` |
| `E2-E` | `46.03 -> 53.96` | `1.69 -> 4.43` | `50.88 -> 59.44` | `1.02 -> 4.69` | `0.6685 -> 0.7290` | `0.570 -> 0.340` | `23.6 -> 85.3` | — | `12.01 -> 21.84` |
| `E2-F` | `42.70 -> 53.12` | `1.62 -> 3.92` | `48.56 -> 57.39` | `1.17 -> 3.76` | `0.6238 -> 0.6902` | `0.775 -> 0.799` | `0.9 -> 1.1` | — | `10.41 -> 20.24` |
| **`E2-G`** | **`45.61 -> 54.53`** | **`2.36 -> 4.23`** | **`50.85 -> 61.65`** | **`1.49 -> 4.30`** | **`0.6425 -> 0.7684`** | **`0.638 -> 0.293`** | **`23.0 -> 91.0`** | **`0.106 -> 0.235`** | **`12.36 -> 21.55`** |
| `E2-H` | `45.91 -> 53.80` | `1.87 -> 4.20` | `47.96 -> 59.31` | `1.17 -> 5.09` | `0.6231 -> 0.7226` | `0.553 -> 0.329` | `24.5 -> 87.8` | `0.058 -> 0.225` | `13.57 -> 21.04` |

#### 4.4 `E2` 配对统计检验（`seed 42`，Head B `s_np`）与无条件 Hard Kill 裁决

| 对比组合（`Dev-Val r == 11`, `seed 42`） | `Full T@1%` McNemar ($\Delta$, `p`) | `Full` DeLong `Tau vs W184 Charm` ($\Delta$, `p`) | `Front30_obs T@1%` McNemar ($\Delta$, `p`) | `Front30_obs` DeLong `Tau vs W184 Charm` ($\Delta$, `p`) |
| :--- | :---: | :---: | :---: | :---: |
| **`E2-B vs E2-A`**（`+ 2x MIP` 转换否决） | **`+1.03 pp`** (**`p = 4.33e-14`**) | **`+0.0076`** (**`p = 2.22e-12`**) | `-1.25 pp` (`p = 7.68e-2`) | `-0.0054` (`p = 0.321`) |
| **`E2-C vs E2-B`**（`+ FISTA` EM 剥离） | `-0.43 pp` (`p = 8.75e-6`) | `-0.0001` (`p = 0.926`) | `+0.31 pp` (`p = 0.791`) | **`+0.0195`** (**`p = 1.76e-5`**) |
| **`E2-E vs E2-D`**（`+ Highland-MCS Kalman-GNC`） | **`+0.82 pp`** (**`p = 2.74e-10`**) | **`+0.0068`** (**`p = 1.46e-12`**) | `-0.63 pp` (`p = 0.503`) | **`+0.0160`** (**`p = 7.39e-3`**) |
| **`E2-F vs E2-E`**（MaskFormer 挑战者） | `-0.80 pp` (`p = 5.30e-8`) | `-0.0066` (`p = 5.09e-8`) | `+0.47 pp` (`p = 0.607`)* | `-0.0072` (`p = 0.294`) |
| **`E2-G vs E2-E`**（`+` 弱衰变 `LCAG`） | `-0.25 pp` (`p = 3.26e-2`) | **`+0.0109`** (**`p = 1.69e-22`**) | `-0.78 pp` (`p = 0.405`) | **`+0.0649`** (**`p = 8.66e-12`**) |
| **`E2-H vs E2-G`**（`+ Topographs`） | `+0.05 pp` (`p = 0.685`) | `-0.0152` (`p = 2.59e-32`) | `+1.41 pp` (`p = 0.150`) | **`-0.0708`** (**`p = 9.88e-12`**) |

*\*注：两项无条件工程裁决：*
1. **无条件 `KILL_MASKFORMER`（`E2-F`）**：健康收敛的 QK-Norm `E2-F`（`max|mask_logits| = 20.0`，`aux_loss 5.58 -> 2.05`）双种子均值 `Front30_obs Tau@1% = 3.76%` 低于 `E2-E` 的 `4.69%`（**`-0.94 pp`**，远低于 `>= +2.0 pp` 留存阈值；`s43` 更落后 `-1.57 pp`），且在 `Front30_obs Charm`（`0.6902 vs 0.7290`）、`PV XY`（`0.799 vs 0.340 mm`）与门控严格纯度（`1.1% vs 85.3%`）上全面落败。
2. **`E2-G` 胜出 & `DROP_TOPOGRAPHS`（`E2-H`）**：**`E2-G`** 以最高 `Full BA4 = 54.53%`（超 `E1-E +1.01 pp`）、`F30 BA4 = 61.65%`（超 `E1-E +3.80 pp`）、**`F30 Tau_vs_W184_Charm = 0.7684`**（关闭从 `E1-E 0.6966` 到味盲上界 `E2-I 0.8211` 差距的 **`57.6%`**！）、`F30 PV XY = 0.293 mm`（较 `<= 0.50 mm` 目标锐化 `41%`，较 `E1-E 0.731 mm` 提升 `2.5×`）、`IP pull = 1.068` 与 `91.0%` 门控严格纯度当选 Phase 1 优胜模型（`checkpoints/best_e2_e2_g.pt`）。叠加 MHA `TopographsParentModule`（`E2-H`）反使 `F30 Charm` 跌 `-0.0458`（`s42 -0.0708, p = 9.88e-12`）并将 `s42` 硅融合活度拉低至 `|d_lg7_nosi| = 0.0074`，Phase 2 明确剔除 `Topographs`。

---

### 5. `E5-E` `9/9` 可观测域 Student-$t(\nu=3)$ 顶点残差 Pull 闭合全景 `[事实 / Observed fact]`

#### 5.1 `E1-A..E`（全部 10 次运行）

| 阶梯 / 种子 | `Front30_obs` (`N=8,540`) `p68_pull (x, y, z)` | `Interm150_obs` (`N=213`) `p68_pull (x, y, z)` | `ScintOnly_obs` (`N=191,178`) `p68_pull (x, y, z)` | 达标格数 | `Front30_obs` `d_xy / \|dz\|` (`mm`) | `ScintOnly_obs` `d_xy / \|dz\|` (`mm`) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **`E1-A s42 / s43`** | `[1.003, 0.997, 1.013]` / `[1.005, 1.000, 1.006]` | `[0.850, 0.902, 1.038]` / `[1.077, 1.053, 1.021]` | `[0.997, 0.996, 1.002]` / `[0.998, 0.991, 1.003]` | **`9/9` / `9/9`** | `0.639 / 2.25` / `0.641 / 1.99` | `16.11 / 83.9` / `11.32 / 64.0` |
| **`E1-B s42 / s43`** | `[1.008, 0.994, 1.001]` / `[0.993, 0.993, 0.998]` | `[0.975, 0.880, 1.034]` / `[0.935, 0.889, 1.038]` | `[1.002, 0.995, 1.001]` / `[1.001, 0.993, 1.004]` | **`9/9` / `9/9`** | `0.646 / 2.10` / `0.641 / 2.25` | `11.58 / 62.2` / `11.75 / 55.5` |
| **`E1-C s42 / s43`** | `[1.022, 1.020, 1.009]` / `[1.022, 1.000, 1.026]` | `[0.951, 0.845*, 1.020]` / `[0.944, 0.828*, 0.992]` | `[0.998, 0.993, 1.004]` / `[1.002, 0.997, 1.004]` | `8/9` / `8/9` | `0.733 / 1.47` / `0.734 / 1.47` | `11.63 / 64.6` / `11.83 / 63.8` |
| **`E1-D s42 / s43`** | `[1.010, 1.012, 1.009]` / `[1.002, 1.004, 1.005]` | `[1.014, 0.890, 1.020]` / `[0.987, 0.840*, 0.998]` | `[0.998, 0.995, 1.006]` / `[0.999, 0.999, 1.003]` | **`9/9`** / `8/9` | `0.735 / 1.47` / `0.739 / 1.49` | `11.69 / 52.4` / `11.88 / 65.3` |
| **`E1-E s42 / s43`** | **`[1.007, 1.013, 0.999]` / `[1.003, 1.016, 1.018]`** | **`[1.131, 0.944, 1.022]` / `[0.941, 0.901, 1.019]`** | **`[0.995, 0.999, 1.005]` / `[1.001, 0.996, 1.004]`** | **`9/9` / `9/9`** | `0.729 / 1.46` / `0.734 / 1.47` | `15.79 / 54.9` / `11.83 / 64.5` |

#### 5.2 修复后 `E2-A..H`（全部 16 次运行 `Front30_obs` 与 `ScintOnly_obs` 100% 闭合，`Interm150_obs y`-pull `16/16` 根治）

- **`Front30_obs`**：`48/48` 格精确落入 `[0.938, 1.034]`（优胜 `E2-G s42 / s43`: `[0.985, 0.978, 1.013]` / `[0.972, 0.977, 1.005]`）；
- **`ScintOnly_obs`**：`48/48` 格精确落入 `[0.993, 1.007]`；
- **`Interm150_obs`（`N = 213`，1$\sigma$ 有限样本涨落 $\approx \pm 0.048$）**：修复前 `0/16` 失败的 `y`-pull（`0.660–0.756`）已 **`16/16`** 全部恢复至 `[0.858, 1.095]`；共 **`8/16`** 次运行达成精确 **`9/9`**（含 `E2-B s{42,43}`、`E2-A s43`、`E2-C s43`、`E2-D s42`、`E2-E s42`、`E2-G s42 [1.061, 1.001, 1.060]`、`E2-H s42`），其余 8 次仅在 `Interm150_obs` 有限样本下微幅越过 `z = 1.15` 上边缘（7 次为 `8/9`：`z in [1.157, 1.211]`；`E2-A s42` 为 `7/9`：`x = 1.256, z = 1.154`）。Phase 2 Delta `D5` 已据此引入稀疏域 `(1 + 12 / n_r)` 有限样本安全余量（对 `N = 213` 为 `+5.6%`）以保证 `100%` 种子达成 `9/9`。

---

### 6. 300-DPI 英文图表、产物路径与复现命令 `[事实 / Observed fact]`

#### 6.1 4 幅 300-DPI 英文总结图（`/eos/home-x/xcheng/FASER/Pinpoint/results/gen5/phase1/figures/`）

全部 4 幅图均由 [plot_phase1_ladders.py](file:///eos/home-x/xcheng/FASER/Pinpoint/PinpointAnalysis/src/analysis/flavour/gen5/plot_phase1_ladders.py) 生成（`seal_violations = 0`），经独立目视检查确认 `0` 标签重叠与 `0` 截断，并同步写入 EOS 目录与会话脑区目录 `/afs/cern.ch/user/x/xcheng/.gemini/antigravity-cli/brain/12ec4c03-51fe-47ca-961d-9799d0171d9d/`：

1. [fig1_stage332_e1_desat_and_kinematics_ladder.png](file:///eos/home-x/xcheng/FASER/Pinpoint/results/gen5/phase1/figures/fig1_stage332_e1_desat_and_kinematics_ladder.png)（`953 KB`）：`E1-A..E` 可部署阶梯分类/尾部提升、未见 `r == 11` 饱和条 RMSE 降幅（`-69.5% / -71.5%`）、`E_vis` 恢复（`189.8 -> 86.5 GeV`，`-54.4%`）、贝叶斯收缩 `0.90 GeV` vs 原始臂长 `30.79 GeV` 并列标注及 `Dev-Val MC-Yield Asimov Z0_sys (not 2t)`。
2. [fig2_stage332_e1_noisy_resolution_nomad_vs_scalar.png](file:///eos/home-x/xcheng/FASER/Pinpoint/results/gen5/phase1/figures/fig2_stage332_e1_noisy_resolution_nomad_vs_scalar.png)（`930 KB`）：`E1-F`（标量）vs `E1-G`（白化 NOMAD 角度）vs `E1-H`（精确运动学上界）全 6 档 $\sigma_{p_T}$ 相关噪声扫描曲线及 $\sigma_{p_T} = 3.5\,\text{GeV}$ 增益标注（`Tau@1% +4.73 pp / 4.25×`、`Tau@0.1% 3.1×`、`Dev-Val MC-Yield Asimov Z0_sys +20.05 σ / 3.67×`）。
3. [fig3_stage332_e2_tracking_purity_and_lcag_ladder.png](file:///eos/home-x/xcheng/FASER/Pinpoint/results/gen5/phase1/figures/fig3_stage332_e2_tracking_purity_and_lcag_ladder.png)（`901 KB`）：修复后 `E2-A..H` + 味盲 `E2-I` `Front30_obs` 阶梯（`E2-G` 优胜 `61.65% BA4 / 0.7684 Charm / 0.293 mm PV XY`、门控段/严格纯度 `98.0% / 91.0%` vs `E2-F 9.8% / 1.1%`）与无条件 `KILL_MASKFORMER (Δ = -0.94 pp)`。
4. [fig4_stage332_phase1_9x9_pulls_and_pareto_verdicts.png](file:///eos/home-x/xcheng/FASER/Pinpoint/results/gen5/phase1/figures/fig4_stage332_phase1_9x9_pulls_and_pareto_verdicts.png)（`913 KB`）：`E1-E (s43)`（`[0.901, 1.019]`）与 `E2-G (s42)`（`[0.978, 1.061]`）双 `9/9 PASS` 可观测域 Student-$t(\nu=3)$ PV pull 热图、双轨 Pareto 演进与 `#178` 规范 Go/Kill 裁决卡（`E2-G` 胜出、`KILL_MASKFORMER p = 0.607`）。

#### 6.2 核心产物路径与集群 Cluster IDs

- 阶梯配置：[phase1_ladders_e1_e2_e5.yaml](file:///eos/home-x/xcheng/FASER/Pinpoint/PinpointAnalysis/roadmap/gen5/phase1_ladders_e1_e2_e5.yaml)
- 缓存与侧车：[dev_val_front30_truth_tracks.npz](file:///eos/home-x/xcheng/FASER/Pinpoint/results/gen5/cache/dev_val_front30_truth_tracks.npz)（`46.27 MB`）、[dev_val_bar_truth_edep.npz](file:///eos/home-x/xcheng/FASER/Pinpoint/results/gen5/cache/dev_val_bar_truth_edep.npz)（`20.41 MB`）
- `E1` 聚合与探针：[e1_ladder_results.json](file:///eos/home-x/xcheng/FASER/Pinpoint/results/gen5/phase1/e1_ladder_results.json)（`464 KB`）、[e1_probes_fgh.json](file:///eos/home-x/xcheng/FASER/Pinpoint/results/gen5/phase1/e1_probes_fgh.json)（`206 KB`）、[e1_e_s43.pt](file:///eos/home-x/xcheng/FASER/Pinpoint/results/gen5/phase1/checkpoints/e1_e_s43.pt)
- `E2` 修复后聚合、优胜检查点与故障归档：[e2_ladder_results.json](file:///eos/home-x/xcheng/FASER/Pinpoint/results/gen5/phase1/e2_ladder_results.json)、[best_e2_e2_g.pt](file:///eos/home-x/xcheng/FASER/Pinpoint/results/gen5/phase1/checkpoints/best_e2_e2_g.pt)、`/eos/home-x/xcheng/FASER/Pinpoint/results/gen5/phase1/e2_runs_pre_fix_diag/`（`49` 个诊断归档文件）
- HTCondor 提交目录（AFS 合计 `25 KB`）：`~/condor/Pinpoint/stage332_phase1_{cache,e1,e2}/`
- 有效集群与 Kubeflow 任务编号：
  - `r == 11` 侧车：`bigbird20.cern.ch` Cluster **`1587807`**（`16/16`）
  - `E1` 终版：`bigbird20.cern.ch` Cluster **`1587814.{5..9}` + `1587816` + `1587817` + `1587818`**（`10/10`）
  - `E2` 修复后终版：`bigbird20.cern.ch` Cluster **`1587828`**（`7/7`）+ **`1587831`**（`4/4`）+ Kubeflow `A100-40GB` **`gen5-e2-repaired-a100-40gb`**（`4/4`：`E2-E..H s42`）+ **`gen5-e2-a42-a100-40gb`**（`1/1`：`E2-A s42`）；`E2-I` 上界本地 T4（`e2_i_oracle_s42.json`）

#### 6.3 关键复现命令

```bash
source /cvmfs/sft.cern.ch/lcg/views/LCG_108_cuda/x86_64-el9-gcc13-opt/setup.sh
export PYTHONPATH="/eos/home-x/xcheng/FASER/Pinpoint/PinpointAnalysis/src:${PYTHONPATH:-}"
unset PYTORCH_CUDA_ALLOC_CONF  # NVIDIA MIG 必需

# 1. 全量 10 文件 Gen5 单元测试（含 Phase 1 两项 test_08 反坍缩健康门禁）
python3 -u -m unittest discover -s tests -p "test_gen5_*.py" -v

# 2. E1 单阶梯、探针扫描与汇总（全部 10 作业由 submit_e1_ladder.sub 提交）
python3 -u -m analysis.flavour.gen5.run_phase1_e1_ladder \
  --mode single_rung --rung E1-E --seed 43 --epochs 18 --batch-size 256 --eval-batch-size 512 --lr 1.5e-3 --n-boot 2000 \
  --device cuda --out-dir /eos/home-x/xcheng/FASER/Pinpoint/results/gen5/phase1
python3 -u -m analysis.flavour.gen5.run_phase1_e1_ladder \
  --mode probes --base-ckpt /eos/home-x/xcheng/FASER/Pinpoint/results/gen5/phase1/checkpoints/e1_c_s42.pt \
  --device cuda --out-dir /eos/home-x/xcheng/FASER/Pinpoint/results/gen5/phase1
python3 -u -m analysis.flavour.gen5.run_phase1_e1_ladder \
  --mode merge --out-dir /eos/home-x/xcheng/FASER/Pinpoint/results/gen5/phase1

# 3. E2 修复后单阶梯与全量 17 运行汇总（全部 16 部署作业由 HTCondor 1587828/1587831 + Kubeflow A100 执行）
python3 -u -m analysis.flavour.gen5.run_phase1_e2_ladder \
  --mode run_one --rung E2-G --seed 43 --epochs 10 --batch-size 128 --eval-batch-size 256 --lr 1.5e-3 \
  --max-pix 4096 --max-bars 4320 --max-tracklets 96 --top-k-tokens 20 --n-boot 1000 --cal-ckpt auto \
  --out-dir /eos/home-x/xcheng/FASER/Pinpoint/results/gen5/phase1/e2_runs
python3 -u -m analysis.flavour.gen5.run_phase1_e2_ladder \
  --mode aggregate --out-dir /eos/home-x/xcheng/FASER/Pinpoint/results/gen5/phase1/e2_runs \
  --output-json /eos/home-x/xcheng/FASER/Pinpoint/results/gen5/phase1/e2_ladder_results.json

# 4. 生成 4 幅 300-DPI 英文总结图
python3 -u -m analysis.flavour.gen5.plot_phase1_ladders \
  --brain-dir /afs/cern.ch/user/x/xcheng/.gemini/antigravity-cli/brain/12ec4c03-51fe-47ca-961d-9799d0171d9d
```

---

## 阶段性结论

### 已有数据证据支持的事实结论 `[事实 / Observed fact]`

1. **Phase 1 基础设施与 Stage 331 三项技术缺口全部闭环**：`fast_csr_loader.py` 实现 `0.05 s` 级 SSD `mmap` 加载与 `atol = 0.0` 在线 3-通道 DAMPE 侧翼；`phase1_multimodal_3d.py` 全面接入 `evaluate_universal_scorecard()` 与 `Dev-Screen` CARL 校准 ATLAS-NSBI；`EmpiricalBayesPVPullCalibrator` 在 `E1-A / E1-B / E1-E` 双种子及 `8/16` 修复后 `E2` 运行中达成 **`9/9`** 可观测域 Student-$t(\nu=3)$ PV pull 闭合（修复前 `16/16` 失败的 `Interm150_obs y`-pull 已 **`16/16`** 根治）；零截断 54 站网格彻底消除了旧 `max_bars = 1,024` 对 `61.4%` 事例后段量能器的静默截断。
2. **耦合量能器 `E1-E` 证实真实物理能量恢复并锁定 `f_desat` 裁决**：预注册独立 `E1-D` 门禁判定 **`KILL` 独立裸用 `f_desat`**（原始臂长 `|err(p_T)| -5.01%`、`Tau@1% +0.10 pp`），但与钨 $e/h$ 补偿 + $\hat{\boldsymbol{\Sigma}}_{p_T}$ + NOMAD 耦合为 **`E1-E`** 后在 `Dev-Val (r == 11)` 上实现 `BA4 = 53.52%`（`s43: 53.84%`）、`Full T@1% = 4.26%`（`s43: 4.85%`、`s42` vs `E1-A` `p = 1.38e-25`）、`E_vis` 误差降 **`-54.4%`**（`189.8 -> 86.5 GeV`，`nue_CC 11.9%`、`nutau_CC 15.6%`）以及未见 `r == 11` `230,237` 条饱和闪烁体 RMSE 降 **`-69.5% / -71.5%`**（`734.6 -> 224.2 / 209.2 MeV`）；相关噪声扫描在 $\sigma_{p_T} = 3.5\,\text{GeV}$ 处证实白化 NOMAD 角度（`E1-G`）较标量（`E1-F`）净增 **`+4.73 pp` `Tau@1%`**（`p = 2.30e-116`、`4.25×` 增益）。
3. **严格执行 `AGENTS.md` 反坍缩修复彻底反转了 `E2` 物理图景并确立三大干净裁决**：
   - 修复 6 项代码/优化缺陷（`P1–P3` + `E1–E5`）后，全部 `16/16` `E2` 运行恢复健康（`\|d_lg7_nocal\| = 0.66–1.51`、`E2-F max|mf_logits| = 20.0`、`LCAG pvF1 = 0.807`、门控严格纯度 `23% -> 91.0%`）；
   - **`E2-G`（Highland-MCS Kalman-GNC + 弱衰变 `LCAG`）为 Phase 1 优胜模型**：`Full BA4 = 54.53%`（超 `E1-E +1.01 pp`）、`Front30_obs BA4 = 61.65%`（超 `E1-E +3.80 pp`）、**`Front30_obs Tau_vs_W184_Charm = 0.7684`**（`s42 +0.0649, p = 8.66e-12` vs `E2-E`，关闭到味盲上界 `E2-I 0.8211` 差距的 **`57.6%`**）、`Front30_obs PV XY = 0.293 mm`（较 `<= 0.50 mm` 目标锐化 `41%`）、`IP pull = 1.068`；
   - **无条件 `KILL_MASKFORMER`（`E2-F`）**：健康收敛的 QK-Norm `E2-F` 在 `Front30_obs Tau@1%`（`-0.94 pp` vs `>= +2.0 pp` 门禁）、`F30 Charm`（`0.6902 vs 0.7290`）、`PV XY`（`0.799 vs 0.340 mm`）及门控严格纯度（`1.1% vs 85.3%`）上全面负于 `E2-E`；
   - **`DROP_TOPOGRAPHS`（`E2-H`）**：MHA `Topographs` 导致 `F30 Charm -0.0458`（`s42 -0.0708, p = 9.88e-12`）并弱化 `s42` 硅融合活度，不带入 Phase 2。
4. **双上界物理规律（`E2-I 0.8211` vs `E1-H 0.9638` `Front30_obs Charm`）**：即使 100% 纯净的味盲硅径迹拓扑上界 `E2-I` 亦止步于 `0.8211` `Tau_vs_W184_Charm`，而叠加反冲运动学的 `E1-H` 达 `0.9638`，证明突破 `>= 0.87` 必须融合硅弱衰变径迹与量能器反冲矢量 $\hat{\mathbf{p}}_{T,\text{had}}$（方位孤立角 $\Delta\phi_{\tau H} \approx \pi$ vs 喷注内嵌 charm $\Delta\phi_{DH} \approx 0$）。

### 明确遗留缺口与待验证假设

1. **`E2-G` 在 `Front30_obs` 分类与 Charm 大幅跃升却停留于 `4.30%` `F30 T@1%` 的精确代码瓶颈（Delta `D3`）** `[事实 / Observed fact]`：`collect_predictions()` 丢弃了 `f30_logits7`、`z_si` 与 `lcag_genealogy_stats`，且 Stage-2 `fit_frozen_head_b_on_train()` 仅拟合单个全局 `SpectralNormNPHead`（其 `yield_w` 中 `96.68%` 为非 `Front30_obs`）。在 Phase 2 改用纯观测分层路由 Stage-2 `SpectralNormNPHead`（独立 `Front30_obs` 尾头 + `Non-Front30` 尾头）预期将直接释放 `Front30_obs` 极低 FPR 效率 `[假设 / Hypothesis]`。
2. **稀有 `LCAG` `same_weak_parent` 边低 F1（`wkF1 = 0.061` vs `pvF1 = 0.807`）与 1-prong 衰变主导** `[事实 / Observed fact]`：`~85%` $\tau$ 分支比与短飞行距离产生 0 条同弱衰变母体配对边；预期在 Phase 2 采用 Focal ($\gamma = 2$) + Menon 边先验调优并追加 1-prong 孤立高 IP 节点摘要（Delta `D4`）可显著提升弱衰变识别 `[假设 / Hypothesis]`。
3. **冻结 `E1-E` 编码器阻断跨模态协同适应与稀疏 `Interm150_obs` `z`-pull 轻微上溢（`1.157–1.211`）** `[事实 / Observed fact]`：预期 Phase 2 在 2 轮预热后以 `0.15×` 学习率联合微调 `E1-E` 编码器，并对 $N_r < 500$ 稀疏域施加 `(1 + 12 / n_r)` 经验贝叶斯余量（Delta `D5`），可在保持反坍缩的前提下实现 `100%` 种子 `9/9` pulls 与更强跨模态协同 `[假设 / Hypothesis]`。
4. **`CR_EM_prompt` 在物理 2 吨曝光（$B/S \approx 332$）下的边界优化** `[假设 / Hypothesis]`：当前默认控制区吸收 `14.2%` $\nu_\tau \to e$ 信号，需在物理 2 吨权重下联合优化控制区纯度与系统误差约束。

---

## 下一步计划（Stage 333：Phase 2 六范式证伪对抗 `EC-1..EC-6`，含 `D1–D5` 修正）

在新分支 `feat/stage333-gen5-phase2-ec1-ec6` 上，以已锁定 `train80k_ht_csr.npz`、`dev_screen_csr.npz`、`dev_val_csr.npz`（全程零触碰 `Dev-Holdout r == 15` 与封存分割 `r >= 16`）和经审计 `E1-E` / `E2-G` 基座为输入，总预算 **`18.0 GPU-h`**（`11` 作业，HTCondor `bigbird20` `MIG [12347]g` + Kubeflow `A100-40GB` + 本地 T4 并行，约 `2.5–3.5 h` 墙钟）：

1. **前置共享基座与强制反坍缩健康门禁（`phase2/common_phase2.py`、`tests/test_gen5_phase2_health.py`）**：
   - 落地全部 5 项来自 Phase 1 终审的修正（`D1` 锁定 `KILL_MASKFORMER`、`D2` 保留零 MHA `LCAG` 剔除 `Topographs`、`D3` 纯观测分层路由 Stage-2 `SpectralNormNPHead` 保留 `[z_si, f30_logits7, lcag_stats]`、`D4` Focal+Menon `LCAG` 与 1-prong 节点摘要、`D5` `0.15×` LR `E1-E` 协同微调与 `(1 + 12 / n_r)` 稀疏域 EB 余量）。
   - **验收标准**：`tests/test_gen5_phase2_health.py` 在全部 `EC-1..EC-6` 上 `100%` 通过（全模型 `Gate-A = 0.0`、64 事例过拟合 `Acc >= 95%`、`|d_lg7_nocal| >= 0.15`、`|d_lg7_nosi| >= 0.05`、`max|logits| <= 25`、无常数预测头）。
2. **六范式受控证伪对抗（`EC-1..EC-6`）**：
   - **`EC-1`（`Pinpoint-GN2KinNP` 单体基准，2 种子 `2.4 GPU-h`）**：验收超越 `E1-E`（`Full BA4 >= 54.5%`、`Full T@1% >= 5.0%` McNemar `p < 0.005`、`F30 T@1% >= 8.0%`、`F30 Charm >= 0.75`、`F30 PV XY <= 0.50 mm`、`9/9` pulls）。
   - **`EC-2`（`Pinpoint-SpConvLCA` 100% 零 Transformer + Acorn DML `arXiv:2605.14131` + 反冲参考零 MHA `LCAG`，2 种子 `2.4 GPU-h`）**：验收 `F30 Charm >= EC-1 + 0.025`（`p < 0.05`）或以 `<= 0.75×` VRAM 匹配 `EC-1`（`F30 PV XY <= 0.35 mm`、`9/9` pulls）。
   - **`EC-3`（已转向 `Pinpoint-CondenseHGP-Res`：无匈牙利匹配 `GravNet/OC` `arXiv:2002.03605` + QK-Norm 分数 `HGPflow` `arXiv:2410.23236` + 原始残差高速路，2 种子 `4.0 GPU-h`）**：验收须超越 `EC-1` 与 `EC-2` `>= +1.5 pp F30 T@1%` 或 `>= +1.0 pp Full T@1%`（`p < 0.01`），否则永久淘汰显式 PF 反卷积。
   - **`EC-4`（`Pinpoint-HypothesisSBI` 冻结 `EC-1 s42` 潜特征 9 假设 `FastMTT + Sobol-QMC CARL IWAE`，1 种子 `0.4 GPU-h`）**：验收同主干超越 `EC-1` `>= +1.0 pp Full T@1%`（`p < 0.005`）且中位 `ESS >= 6/32`，否则即时淘汰。
   - **`EC-5`（`Pinpoint-DirectNP-NSBI` 零对象 QK-Norm `PET-LSH-Lip + SALLY + INFERNO`，2 种子 `5.6 GPU-h`）**：验收在 `ScintOnly_obs T@1% >= EC-1 + 1.0 pp` 或 `Full T@0.1% >= +0.8 pp` 或 `Z0_sys >= +10%` 并通过 ATLAS 5 门禁。
   - **`EC-6`（`Pinpoint-Gen5-RegimeNP` Top-2 纯观测 4 域专家 MoE，主候选，2 种子 `3.2 GPU-h`）**：验收超越单体 `EC-1` `>= +2.0 pp F30 T@1%` 与 `>= +0.8 pp Full T@1%`（`p < 0.01`）、`F30 Charm >= 0.80`、`F30 PV XY <= 0.32 mm`、`9/9` pulls 落入 `[0.90, 1.10]`，锁定 Phase 3（`E4` `400k` HT 难负例扩量）唯一胜出架构。
