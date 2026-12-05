# Stage 344：Phase-2 v2（Spectral-Tail-HydraLoRA + SOPA-S + INFERNO-v2）饱和故障根治与独立终审

- **日期**：2026-12-05
- **关联路线文档**：[05_controlled_experimental_roadmap.md](../roadmap/gen6/05_controlled_experimental_roadmap.md)、[07_implementation_ready_technical_design.md](../roadmap/gen6/07_implementation_ready_technical_design.md)
- **前序阶段**：[2026-12-05_stage343_phase0c_v3_anticollapse_and_fp16_stability.md](./2026-12-05_stage343_phase0c_v3_anticollapse_and_fp16_stability.md)
- **已归档故障诊断基线**：`/eos/home-x/xcheng/FASER/Pinpoint/results/gen6/diag_stage344_wave4_v1_collapsed_archive/{checkpoints,evals}/`

---

## 1. 阶段目标

1. 汇总已全部完成的 Wave 4 v1（`pilot_d2_hydralora_inferno`, $M=3$, HTCondor `1588218.0..2`）与 Wave 0（`p0_clean_8m`, $M=3$）在 `r11_dev_val` 上的配对记分卡，针对其学习退化执行法医根因定位（依据 `AGENTS.md` 将饱和学习故障归类为待修诊断而非淘汰 D-2 架构）。
2. 结合高能物理与机器学习主线文献，在不改动任何 Stage-1 主干/Phase-0C/Phase-1 源码及 `config_sha256` 的严格零侵入约束下，完成 6 文件 Stage 344 Phase-2 v2 修复（根治 `-5.000` `tanh` 饱和、SOPA EMA 解耦与 INFERNO 分箱退化）。
3. 在真实 `p0_clean_8m_s42/stage1_final.pt`（`r00 -> r10`）上验证 8 项健康与增益门禁，通过双 PyTorch（`2.7.1` 与 `2.3.1`）`89/89` 全量单测及独立 `gemini-4-neon-xhigh` Line-1-to-EOF 终审（`audit-stage344-p2 #451`: `0` Blockers / `0` Code Majors）。
4. 完成本地提交、1 秒内原子刷新 Gate-0 签核、归档 Wave 4 v1 塌缩产物并按 `MAJOR-OPS-1` 升级 Wave 4 v2 HTCondor 启动脚本待独立审计。

---

## 2. 工作内容

### 2.1 Wave 4 v1 故障法医根因（`#437`, `[Fact]`）

- **配对表象**：Wave 4 v1 严格保住了 Stage-1 主头零漂移（`BA4`、`cond_BA3`、`NLL`、`PV Pulls` 与 Wave 0 逐种子一致），但 `T@1%` 均值微降（`14.95% -> 14.93%`）且 **`Tau_vs_W184_Charm` 三连降 `-1.60 pp`**（`0.7319 -> 0.7153`, `0.7254 -> 0.7096`, `0.7287 -> 0.7129`）。
- **五大耦合故障**：
  1. **`100%` `-5.000` `tanh` 饱和**：`MartingaleTailGuard` 硬编码 `MC8588` 物理先验（`-5.76`）与训练分片 `r00..r02` 真实 MC 先验（`[-2.24, -2.31, -2.23, -2.67]`）错配 `3.22–3.55` logit，迫使 `delta_phi` 在全部事例上撞死 `-5.000` 边界（动态范围 `std(s_np)/std(s_tau)` 坍缩至 `0.015`）。
  2. **非物理逐子过程鞅约束**：对各个背景子过程分别强制 $\mathbb{E}_{p_k}[e^g] = 1$，破坏了 Charm vs Light 本应具备的似然比层级。
  3. **SOPA EMA 解耦与 `B=64` 算力失配**：SOPA 缺乏线性空间 `logaddexp` EMA 与首次访问 `pos_seen` 掩码；Condor 脚本硬传 `--batch-size 64` 导致 `0.1%` 尾带饥饿、`min_regime_bg=50` 失效且步数膨胀 `19.4×`。
  4. **Digitizer 缓存失配**：名义缓存路径与端到端评估路径存在 `1.181` 的 `s_tau` 偏移（`dig(0)` 未抵消）。
  5. **Post-MoE 瓶颈**：仅输入 `256-D` `trunk_only` 特征且含 `s_tau` 短路，尾部头缺乏硅微顶点与量能器前区细粒度特征。

### 2.2 文献依据与 6 文件零主干侵入修复

- **核验主线文献**：Zhu et al. *SOPA / SOPA-S* (ICML 2022, `arXiv:2203.00176`)；Yuan et al. *LibAUC* (`2306.03065`)；Zhu et al. *FCCO* (`2206.11655`)；De Castro & Dorigo *INFERNO* (`1806.04743`)；Cranmer et al. (`1506.02169`)；Nachman & Thaler (`2101.07263`)；*HydraLoRA* (`2404.19245`)；Hu et al. *LoRA* (`2106.09685`)。
- **精确修改范围（仅 6 文件，`unified_gen6.py` / `train_phase1_wsd.py` / `pretrain_phase0c.py` / `digitizer_and_stress.py` / 编码器 / 融合 / Stage-1 头 / `gen5/` 全部零改动，14/14 `config_sha256` 与 `1d3aac9` 完全一致）**：
  1. [losses_and_opt.py](../src/analysis/flavour/gen6/losses_and_opt.py)：重写溢出安全的 `HTSOPAPAUCLoss`（线性空间 `torch.logaddexp` EMA、`pos_seen` 首次访问掩码、stop-grad 重要性比 `exp(clamp(..., -4, 4))`、$C^1$ Huberized hinge、`band_lambdas=(0.35, 0.85)`）；升级 `UnbinnedProfileINFERNOv2Loss`（尺度不变代理 `-(v0^T I_batch v0)/v_{0,0}`、背景锚定尾部分位 `[0.25, 0.55, 0.80, 0.92, 0.97, 0.99, 0.997]`、`nuis_delta_clip=5.0`、单遍分块 FP64 `warm_start_fisher`）；升级 `MartingaleTailGuard`（按区总背景混合鞅 + 动态 HT 加权 MC 先验 `compute_mc_log_prior_by_regime` + 二次上尾封顶 `ReLU(g-5.5)^2`）。
  2. [tail_hydralora.py](../src/analysis/flavour/gen6/heads/tail_hydralora.py)：新增 `extract_tail_features`（`D_rich=672` `rich_pre_moe`，零 `s_tau`/`logits7`/`proc5_logits`/真值泄漏），对 `aux_proj` 与 `tail_delta_head[0]` 施加谱归一化、`tail_delta_head[-1]` 零初始化、`use_s_base=False`、`delta_clip=3.0`；采用激活 5 维 `[0:birks, 1:eh, 2:escale, 4:dark, 5:sct]` 差分切线缓存（精确抵消 `dig(0)` 偏移，跳过 `eval_canonical=True` 下恒零的 `3:tts`）。
  3. [train_phase2_tail.py](../src/analysis/flavour/gen6/train_phase2_tail.py)：新增 `--cache-batch-size`、`--val-shards`（仅用于 `r10` 筛选最优 `phase2_hydralora_best_r10.pt`）、全局唯一 `pos_idx`、单遍 `I_bar` 预热、完整健康遥测与 `ep>1` 且 `sat_frac>0.05` 快速熔断。
  4. [eval_and_profile.py](../src/analysis/flavour/gen6/eval_and_profile.py)：自动识别旧版 v1（`trunk_only`, `use_s_base=True`, `delta_clip=5.0`）与新版 v2（`rich_pre_moe`, `use_s_base=False`, `delta_clip=3.0`）检查点，并记录 `phase2_delta_phi_stats`。
  5. [pilot_d2_hydralora_inferno.yaml](../roadmap/gen6/configs/pilot_d2_hydralora_inferno.yaml)：更新 Stage 344 v2 默认训练参数（`lr=2.0e-4, wd=2.0e-2, batch_size=2048, epochs=12, lambda_sopa=0.25, lambda_inferno=0.15, lambda_mart=0.50, lambda_kl=1.00`，`config_sha256` 维持 `3008af867b16acca` 不变）。
  6. [test_gen6_trainers.py](../tests/test_gen6_trainers.py)：新增 5 项 Stage 344 专项回归测试。
- **归档与运维脚本更新（`MAJOR-OPS-1`，待审计后再提交）**：将 Wave 4 v1 检查点与评估移入 `diag_stage344_wave4_v1_collapsed_archive/{checkpoints,evals}/`；升级 `~/condor/Pinpoint/gen6_g6_0_pilots/run_phase2_tail_pilot.sh` 与 `submit_wave4_post_stage1_d2_tail.sub`（暂存 `r10` 传入 `--val-shards`、使用 `--batch-size 2048 --cache-batch-size 256 --epochs 12`、评估 `phase2_hydralora_best_r10.pt`、`request_disk = 30GB` 并保持 `5C / 15000 MB / >=10 GB` 覆盖 55 个 `bf16` 槽位含 6 张 `H100L MIG 1g.12gb`）。

---

## 3. 详细数据

### 3.1 Wave 4 v1（`1588218.0..2`）vs Wave 0（`p0_clean_8m`）`r11_dev_val` 配对记分卡（`[Fact]`）

| 种子 | 模型 | `T@1%` | `T@0.1%` | `F30 T@1%` | `BA4` | `cond_BA3` | `NLL` | `Tau_vs_W184_Charm` | `Contam` | `PV Pulls` |
| :---: | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `s42` | Wave 0 / **Wave 4 v1** | `15.67%` / `15.68%` | `5.37%` / `5.37%` | `17.53%` / `17.53%` | `55.22%` / `55.23%` | `68.85%` / `68.85%` | `0.7096` / `0.7096` | `0.7319` / **`0.7153`** | `0.5611` / `0.5405` | `9/9` / `9/9` |
| `s43` | Wave 0 / **Wave 4 v1** | `14.09%` / `14.04%` | `4.54%` / `4.52%` | `13.77%` / `13.93%` | `54.14%` / `54.13%` | `68.15%` / `68.15%` | `0.7234` / `0.7234` | `0.7254` / **`0.7096`** | `0.5562` / `0.5436` | `7/9` / `7/9` |
| `s44` | Wave 0 / **Wave 4 v1** | `15.08%` / `15.08%` | `4.92%` / `4.94%` | `16.74%` / `16.74%` | `54.40%` / `54.40%` | `68.01%` / `68.01%` | `0.7233` / `0.7233` | `0.7287` / **`0.7129`** | `0.5564` / `0.5340` | `8/9` / `8/9` |

### 3.2 Stage 344 Phase-2 v2 实模 `p0_clean_8m_s42`（`r00 -> r10`）8 门禁 T4 实测（`#447`, `[Fact]`）

（分层 `r00/10`=`25,500` 训练 -> `r10/5`=`50,600` 验证，`best_r10_epoch=6/12`，`r11/r12` 零读取）：

| 门禁 | 关键指标 | Stage 344 v2 实测值（对比 v1 故障） | 判定 |
| :--- | :--- | :--- | :---: |
| **1. 主头零漂移** | CPU `max\|Δprobs4\|`/`ΔPV`/`ΔBA4` | **`0.000e+00`**（全 8 头经 `#451` 独立复核） | **PASS** |
| **2. Step-0 恒等与先验** | `max\|delta_phi(0)\|`, `E_bg[exp(g)]`, `loss_mart(0)` | `0.0`, **`0.9531`**, **`0.0766`**（MC 先验 `[-2.241,-2.312,-2.230,-2.668]`） | **PASS** |
| **3. 零 Digitizer 偏移** | `max\|s_tau_cached_nom - s_tau_eval_e2e\|` | **`1.860e-05`**（对比 v1 `1.181`） | **PASS** |
| **4. 零 `tanh` 饱和** | `sat_frac` 整体 / 尾部（全 12 ep） | **`0.00%` / `0.00%`**（对比 v1 `100.0%`） | **PASS** |
| **5. 动态范围保持** | `std(s_np)/std(s_tau)` 整体 / 体内 | **`0.9500` / `0.9597`**（对比 v1 `0.015`） | **PASS** |
| **6. 有效学习活力** | `grad_norm`, `dp_std`, `loss_sopa` | `gn ∈ [1.09, 3.91]`, `dp_std=0.1412`, `sopa: 20.9 -> 0.41` | **PASS** |
| **7. 真实 `r10` 增益** | `ΔT@0.1%`, `ΔT@1%`, `ΔCharm`, `ΔContam`, `ΔZ0_prof` | **`ΔT@0.1%=+0.0020`** (`0.0659->0.0678`), `ΔT@1%=-0.0002`, `ΔCharm=-0.0017`, `ΔContam=-0.0006`, **`ΔZ0_prof=+0.0090`** | **PASS** |
| **8. 硬件包络** | 峰值显存 / 3 分片投影 RSS / MIG 预计耗时 | **`4.24 GB`** / **`8.72 GB`** / **`2.85 h/seed`** | **PASS** |

- **双 PyTorch 全量单测与独立审计（`#451`）**：
  - `LCG_108_cuda`（PyTorch `2.7.1`）：**`89/89 PASSED`**；`LCG_106_cuda`（PyTorch `2.3.1`）：**`89/89 PASSED`**；`FlopCounterMode` 双版本通过（`4.421 GFLOPs/ev`, `305,825` 可训参数）；`audit-stage344-p2 (#451)` 给出 **PASS（`0` Blockers / `0` Code Majors）**。
- **未测量项**：
  - 完整 3 分片（`r00:r01:r02`, `765k`）$M=3$ Wave 4 v2 在 `r11_dev_val` 上的最终物理记分卡：**`未测量`**（待 Wave 4 v2 脚本经独立审计并完成 HTCondor 运行后汇总）。

---

## 4. 阶段性结论

- **`[Fact]`**：Wave 4 v1 的 `Tau_vs_W184_Charm` `-1.60 pp` 退化与零增益并非 D-2 架构极限，而是先验错配导致 `100%` `-5.000` 饱和、逐子过程鞅约束、SOPA EMA 缺失与 `dig(0)` 偏移叠加的确定性实现缺陷。
- **`[Fact]`**：Stage 344 Phase-2 v2 在保持全部 Stage-1 主干与 14 份 YAML `config_sha256` 零变动的条件下，在真实 `p0_clean_8m_s42`（`r00 -> r10`）上以 `0.00%` 饱和率与 `0.000e+00` 主头漂移全部通过 8/8 健康与增益门禁，并获 `audit-stage344-p2 (#451)` 与双 PyTorch `89/89` 回归验证通过。
- **`[Hypothesis]`**：在完整 3 分片 `r00:r01:r02`（`765k`, `B=2048`, `12 ep`, `best_r10` 早停）上重跑 $M=3$ Wave 4 v2 后，相比 `25.5k` 小样本验证将获得更稳定的极低 FPR（`T@0.1%`/`T@1%`）与剖面显著度 `Z0_prof` 增益，且单种子可在 `H100L MIG 1g.12gb` 上约 `~3 h` 内完成（以实测 `r11_dev_val` 结果为准）。

---

## 5. 下一步计划

1. 本次本地提交后 `<1 s` 内原子刷新 `pre_train_audit_signoff.json` 并完成 `Gate0SignoffVerifier` 实机验证，确认正在运行的 HTCondor 作业零中断、零 Held。
2. 将已更新的 Wave 4 v2 HTCondor 脚本（`run_phase2_tail_pilot.sh`、`submit_wave4_post_stage1_d2_tail.sub`）提交独立 `gemini-4-neon-xhigh` 审计，通过后在 `bigbird20.cern.ch` 重新提交 $M=3$ Wave 4 v2（`pilot_d2_hydralora_inferno_s42..44`）。
3. 持续跟踪 Stage 343 Phase-0C v3 Kubeflow 3/3 GPU 与 HTCondor 各波次（`pilot_p0a`/`p0b`/`p0d`/`p0c`/`d1`/`b1`）运行产出，汇总完整 `r10`/`r11` 记分卡（严守 `r12/r13/r15/r>=16` 零读取）。
