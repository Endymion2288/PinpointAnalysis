# Stage 342：Pinpoint-Gen6 v2 故障法医诊断、文献驱动稳定化修复、独立终审与 29 作业联合舰队重启

- **日期**：2026-12-03
- **关联路线文档**：[05_controlled_experimental_roadmap.md](../roadmap/gen6/05_controlled_experimental_roadmap.md)、[07_implementation_ready_technical_design.md](../roadmap/gen6/07_implementation_ready_technical_design.md)
- **前序阶段**：[2026-12-03_stage341_gen6_r3_cache_audit_and_pilot_launch.md](./2026-12-03_stage341_gen6_r3_cache_audit_and_pilot_launch.md)
- **归档诊断基线**：`/eos/home-x/xcheng/FASER/Pinpoint/results/gen6/diag_stage342_archive/p0_clean_8m_s42_d6fba7a/{checkpoints,evals,logs}/`

---

## 1. 阶段目标

1. 对 Stage 341（提交 `d6fba7a`）首份完成的 `p0_clean_8m_s42`（HTCondor `1588055.0`）性能落差及 Kubeflow AMD MI100 `fp16` 两次 `NaN` 故障执行全链路法医诊断，立即止损清理全部 `d6fba7a` 异常作业与半途检查点。
2. 检索并核验高能物理与机器学习稳定化论文，系统修复硅探测器失活、Pre-RMSNorm 权重爆炸与 MoE 路由塌缩、模态竞争饿死、FAMO 偏移与 `fp16` 非有限溢出、谱仪多径特征缺失及 `Front30` 样本饥饿。
3. 在本地 Tesla T4（`fp16`）真实 `r00 -> r11` 分片上完成小样本内部健康与真实学习拟合验证，并经全新独立 `gemini-4-neon-xhigh` Line-1-to-EOF 终审达成 **0 Source Blockers / 0 Source Majors** 及全量 `pytest` 100% 通过。
4. 完成本地 Git 提交与 Gate-0 `pre_train_audit_signoff.json` 重签，正式重启 Gen6 v2 联合 GPU 舰队（`3/3` Kubeflow + `26` 优先级分层 HTCondor 作业，全程开启 `--regime-oversample`，严禁触碰 `r12/r13/r15/r>=16`）。

---

## 2. 工作内容

### 2.1 `d6fba7a` 止损归档与法医根因定位（`[Fact]`）

- **止损与清理**：取消 `bigbird20.cern.ch` 全部 `d6fba7a` 集群（`1588055, 1588086, 1588057, 1588059, 1588087`）并删除 Kubeflow 3 项 GPU Jobs；将 `1588055.0` 完整检查点、评估与日志归档至 `diag_stage342_archive/p0_clean_8m_s42_d6fba7a/`；清空 `checkpoints/`、`evals/` 与 `logs/g6_0_pilots/`（`72.741 GB` 无损 R3 缓存未改动）。
- **同口径基线校准（`r11 Dev-Val`, `N=252,667`, 无权 Head A）**：`d6fba7a` `p0_clean_8m_s42` 实测 `Full T@1%=12.54%`, `F30 T@1%=13.30%`, `BA4=51.63%`, `cond_BA3=65.35%`, `NLL=0.7543`, `F30 PV medXY=9.64 mm / med|dZ|=32.34 mm`；同口径 Gen5 单模型从零基线 `e4_g_s42` 为 `18.59% / 24.73% / 56.00% / 69.62% / 0.6825 / 0.214 mm / 2.35 mm`（落差 `-6.05 pp Full T@1%`、`-11.43 pp F30 T@1%`、`45×` PV XY 与 `14×` PV Z 退化）。
- **四大实测根因 + MI100 `fp16` 溢出**：
  - **RC-1（硅前端 100% 失活 + `±15 mm` PV 截断 + `-1650 mm` 冲击）**：无径迹/簇监督下 `MaskFormerTrackVtxDecoder` 学得 `exist_logits=-9.72`（`exist_prob=3.6e-5..9.2e-5 < 0.1`），`100% Front30` 事例 `trk_mask_sum == 0`（`si_enc L0 grad=0.0006` vs `cal_bb=0.6031`）；`ple_film_heads.py` 以 `anc + 15*tanh(raw/15)` 硬截断距真 PV 平均 `45.1 mm` 的 `cal_start_z`；`NDIVEBilloirV2` 在 `any_t=False` 输出原始 `z_kink=-1650.0 mm` 毒化 `RMSNorm(ctx_raw)`（`z_ctx` 事例间标准差在 `Front30` 坍缩 `8×`：`0.999 -> 0.126`）。在 Gen5 `e4_g_s42` 归零硅特征因果消融复现 `-13.5 pp F30 T@1%`（`31.50% -> 18.00%`）。
  - **RC-2（Pre-RMSNorm 权重爆炸致 MoE / `TopoDecay` / 融合 / 去饱和集体塌缩）**：5-ep 平台 `lr=1.5e-3` + 极小 `wd=2e-4` 导致 `heads.in_proj`（`w1=131.3`）将 `h0` 推至 `7,673–10,339`，以 `10,000:1` 淹没 `o_route`，`router_logits=[+939,+197,-194,-331]` 使 100% 事例塌缩到 `moe_gate=[1,0,0,0]`（Experts 1–3 失活）；`MIParT`（`qkv=52.0`）将 `p_iso`/`p_bulk` 直流偏置推高至 `18,542 / 24,276`，经 `RMSNorm` 变成常数向量（`std=0.0002 / 0.0067`，消融贡献 `0.00 pp`）；`CleanGlobalGatedFusion` 将 `96.5–98.7%` 权重压在 `z_si≡0` 上（`z_cal` 仅 `0.00–0.02%`）；`CleanDAMPEDesat` 无监督致 `e_hat/e_floor p95=1.0000`；最终 8M 模型 >90% 性能仅由单一 128d `st_54` 向量承载。
  - **RC-3（`Front30` 采样饥饿）**：无权 `r00:r01:r02`（`765k`）较 Gen5 `800k` 池少 `3.38× Front30`（`25.5k` vs `86.1k`）与 `3.33×` $\nu_\tau$。
  - **RC-4（Gen5 `dbbdb51 f_late` 物理捷径剥离 + 4 项谱仪观测特征缺失）**：冻结 `e4_g_s42` 去除 `scint_time_grid`（`f_late > 2.5 ns`）使 `Full T@1%` 从 `18.41%` 骤降至 `3.30% / 5.77%`；此外 Gen6 `spec_feat_clean` 缺少纯观测涂抹后的 `n_inbore_tracks`、`has_os_dimuon`、`dimuon_p_sum_gev`、`inbore_hit_frac`。
  - **MI100 ROCm `fp16` 非有限溢出**：`PrimaryFlooredEMAFAMO` 缺少 `torch.isfinite` 保护致瞬时 `fp16` 溢出永久毒化 `ema_loss`/`xi`（`p0_clean_8m_amd_fp16_s42` step 6800）；`_MIParTBlock` 在 `autocast(fp16)` 内未归一化计算 `el * er` 超出 `65,504` 上限（`pilot_c2_topodecay_amd_fp16_s42` step 2000）。

### 2.2 文献检索依据与 Gen6 v2 架构/训练/采样修复

全部 16 篇核验文献及其在 Gen6 v2 中的直接工程映射：

| 类别 | 核验论文（作者、会议/年份、arXiv ID） | Gen6 v2 落地修复 |
| :--- | :--- | :--- |
| 归一化与权重平衡 | Dehghani et al. *ViT-22B* (ICML 2023, `2302.05442`); Ding et al. *CogView* (NeurIPS 2021, `2105.13290`); Gemma Team *Gemma 2* (`2408.00118`); Wortsman et al. (ICLR 2024, `2309.14322`); Kosson et al. *Rotational Equilibrium* (ICML 2024, `2305.17212`); D'Angelo et al. (NeurIPS 2024, `2310.04415`); Hägele et al. *WSD* (NeurIPS 2024, `2405.18392`); Loshchilov et al. *nGPT* (ICLR 2025, `2410.01131`) | `topodecay.py` FP32 逐头 QK-Norm + Sandwich-RMSNorm + `res_scale=0.1` + FP32 `el*er/sqrt(dim)` + `pre_pool_norm`；`ple_film_heads.py` Sandwich-RMSNorm + `res_gate=0.1`；全 14 份 YAML 提升 `weight_decay: 1.0e-2`、`grad_clip_norm: 2.0`、`warmup_frac: 0.08` |
| MoE 防塌缩 | Zoph et al. *ST-MoE* (`2202.08906`); Wang et al. *Aux-Loss-Free LB* / *DeepSeek-V3* (`2408.15664` / `2412.19437`); Chi et al. *X-MoE* (NeurIPS 2022, `2204.09179`) | `ple_film_heads.py` FP32 $\ell_2$-归一化 `[F.normalize(h0), o_route]` 路由 + `+2.0 * o_route[:, :4]` 物理先验偏置 + `+0.01` `router_z_loss` |
| Set/MaskFormer 径迹与顶点 | Cheng et al. *Mask2Former* (CVPR 2022, `2112.01527`); Li et al. *DN-DETR* (CVPR 2022, `2203.01305`) | `silicon.py` / `silicon_fullpix.py` 仅在主掩码塌缩且 `clean_ev_cnt >= 2` 时启用条件 top-K 回退（`sw > 0.1`, 上限 `clean_ev_cnt // 2`）；接入 `cl_origin_logits`、`cl_trk_emb`（连续 256 簇切片且 `has_pos` 门控防纯排斥）、`f30_si_logits7`；`NDIVEBilloirV2` `~any_t` 清零零冲击；`ple_film_heads.py` 放宽 Front30 PV 至 `120*tanh(raw/6)` + 可学置信门控 `ndive_blend_logit=-1.73` + `ndive_sc_ok` |
| 多模态防饿死与量能器/谱仪 | Wang et al. (CVPR 2020, `1905.12681`); Peng et al. *OGM-GE* (CVPR 2022, `2203.15332`); Huang et al. *Modality Competition* (ICML 2022, `2203.12221`) | `mcs_hgpf_uot.py` 将 `CleanGlobalGatedFusion` 换为 Pre-RMSNorm 拼接+残差融合（含 `n_cal < n_p` 安全填充）；`calorimeter.py` 升级 2 轮 `_StereoStationNexusBridge` + 5 向量分区读出并接入 `cal_logits7`、`bar_true_edep_mev`（50/50 饱和/非饱和平衡）、`e_hat_sum_mev`、`cal_kin_vec_pred`；`spectrometer.py` 补回 4 项涂抹多径纯观测特征，使用精确 `SAGITTA_CONST_GEV_MM=100.8202`、`IN_BORE_R_MAX_MM=95.0` 及静态贪心去重循环 |
| 多任务 FAMO 与纯观测过采样 | Liu et al. *FAMO* (NeurIPS 2023, `2306.03792`) | `losses_and_opt.py` 为 `PrimaryFlooredEMAFAMO` 增加无同步 `torch.isfinite` 保护；`student_t_vtx_nll_positive` 改用分区域参考尺度 `[0.05, 0.05, 2.0, 2.0]` + 物理下限 `[min_scale_mm, min_scale_mm, 0.10, 0.10]` + `+3.10` 平移，实现硅区低至 `2.5 μm` 零梯度截断；`data_pipeline.py` 新增纯观测 `RegimeObservableOversampler`（`Front30 3.0× / InBore 1.5×`, `rn_log_u7 == 0` 严格保真贝叶斯后验） |

- **启动脚本升级**：为 `~/condor/Pinpoint/gen6_g6_0_pilots/{run_phase1_pilot.sh,run_phase0c_then_phase1.sh}` 及 `~/condor/Pinpoint/gen6_kubeflow/` 全部 5 份 Phase-1 YAML 添加 `--regime-oversample`，验证 `bash -n` 与 `kubectl create --dry-run=server` 全部通过。

---

## 3. 详细数据

### 3.1 本地 Tesla T4（`fp16`）真实 `r00 -> r11`（4,000 分层事例）小样本健康与学习实测（`[Fact]`）

执行配置：`--smoke-test-only --regime-oversample --num-workers 2`，全程 **`0` NaN**，`src/analysis/flavour/gen5/` 差异 **`0` 字节**：

| 指标 | `d6fba7a` `p0_clean_8m_s42`（已归档故障参考） | Gen6 v2 `p0_clean_8m`（T4 `fp16`, `B=32`, 600 steps） | Gen6 v2 `pilot_p0b_floorless_kink`（T4 `fp16`, `B=8×4`, 300 steps） | Gen6 v2 `pilot_c2_topodecay`（T4 `fp16`, `B=32`, 100 steps） |
| :--- | :---: | :---: | :---: | :---: |
| 吞吐 / 峰值 VRAM / NaN 次数 | H100 全训（已归档） | `45.7 evt/s` / `4,455 MB` / **`0`** | `8.2 evt/s` / `7,437 MB` / **`0`** | `45.6 evt/s` / `4,912 MB` / **`0`** |
| `Front30` `trk_mask_sum > 0` 占比 | `0.0%`（完全失活） | **`100.0%`**（均值 `48.0`） | **`100.0%`**（均值 `64.0`） | 未单测（同构硅前端） |
| `si_enc` `L0` 梯度范数 | `0.0006` | **`3.783`**（主头 `0.095`） | **`3.185`**（主头 `0.792`, `8.3×` 质心） | 未单测 |
| `Front30` PV `medXY` / `med|dZ|` | `9.64 mm` / `32.34 mm` | `13.54 mm` / **`25.33 mm`**（仅 600 步） | `15.83 mm` / **`25.61 mm`**（仅 300 步） | 未单测 |
| MoE 门控（整体 / 分区对角） | `[1.0, 0, 0, 0]`（3/4 死亡） | `[0.128,0.056,0.551,0.265]`；对角 `[0.613/0.569/0.638/0.592]` | `[0.164,0.068,0.494,0.275]`；对角 `[0.654/0.582/0.577/0.621]` | `[0.129,0.068,0.486,0.317]`（4/4 激活） |
| 最大线性层 Frobenius / `h0` 范数 | `132.8` / `7,673–10,339` | **`21.75`** / **`16.50`**（p95 `16.62`） | **`21.39`** / **`16.26`**（p95 `16.31`） | **`21.52`** / 有限 |
| `z_iso` / `z_bulk` / `z_ctx(F30)` std | `0.0002` / `0.0067` / `0.126` | **`0.232`** / **`0.407`** / **`0.574`** | **`0.187`** / **`0.427`** / **`0.718`** | 有限非退化 |
| `CleanDAMPEDesat` `e_hat/e_floor` p95 | `1.0000`（失活） | **`4.927`**（p50 `4.723`） | **`3.837`**（p50 `3.835`） | 有限 |
| `r11` 4k `BA4` / `cond_BA3` / `F30 cBA3` | `51.63%` / `65.35%` / `76.3%`（全训） | `36.78%` / `49.04%` / `57.46%`（600 步） | `42.55%` / `56.88%` / **`67.74%`**（300 步，`+10.3 pp`） | 仅 100 步 `fp16` 稳定性验证 |
| `r11` 4k `NLL` / `ECE` / `W184 AUROC` | `0.7543` / — / — | `0.9402` / `0.0674` / `0.6658` | `1.0413` / `0.0464` / `0.6580` | `nonfin_params=0`, `outputs_finite=True` |

### 3.2 自动化单测与独立 `gemini-4-neon-xhigh` Line-1-to-EOF 终审（`[Fact]`）

- **全量回归测试命令**：`OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4 MKL_NUM_THREADS=4 pytest -q -n 4 --dist loadfile tests/test_gen6_*.py tests/test_gen5_geometry_p0.py tests/test_gen5_seal_and_splits.py`
  - 结果：**`93 passed, 0 failed`**（耗时 `160.02 s`；含 `79/79` Gen6 单测与 `14/14` Gen5 几何/封存单测，覆盖全部新增反塌缩/反截断/谱仪精度/洁净簇门控/FAMO NaN 免疫/连续切片对比学习回归测试）。
- **独立审计闭环**：
  - `audit-v2-enc-fus (#300)` 与 `audit-v2-head-train-ops (#299)` 检出 1 Blocker（`spectrometer.py` 磁铁间隙 `+20.01%` 动量偏置）+ 4 Majors（暗噪声伪造硅径迹、冲突鬼径阻塞真异号双μ、`student_t_vtx_nll_positive` 硅区小尺度截断、`cl_trk_emb` 全局步长 95% 零正例）；全部修复后，全新独立终审代理 `audit-v2-final (#308)` 对 `src/analysis/flavour/gen6/` 全部 8 项生产修复给出 **0 Source Blockers / 0 Source Majors PASS**（其检出的 `tests/test_gen6_trainers.py:1025-1180` 唯一测试代码缺陷 `M1` 已在提交前修复并复跑全量 `pytest` 通过）。

### 3.3 Gen6 v2 29 作业联合 GPU 舰队配置（`--regime-oversample`，严禁触碰 `r12/r13/r15/r>=16`）

| 平台 / Wave | 作业数 | 配置与种子 | `B × accum` (`B_eff`) | 优先级 / 硬件资源 | 完整物理指标（`r10/r11`） |
| :--- | :---: | :--- | :---: | :--- | :---: |
| HTCondor Wave 0 (`submit_wave0_g6_0_foundation.sub`) | `6` | `p0_clean_8m` (`8ep` + `16ep`, `s42..44`) | `128 × 1` (`128`) | `8ep JobPrio=35`；`16ep JobPrio=12`；`>=20GB bf16` | **未测量** |
| HTCondor Wave 1 (`submit_wave1_engine0_fullpix.sub`) | `9` | `pilot_p0a`, `pilot_p0b`, `pilot_p0d` (`s42..44`) | `16 × 8` (`128`) | `JobPrio=30/25`；`49` 槽含 `MIG 2g.24gb` | **未测量** |
| HTCondor Wave 2 (`submit_wave2_engine0_p0c_ssl.sub`) | `2` | `pilot_p0c` (`s43, s44`；`s42` 移交 Kubeflow 单写者) | `24×4 -> 32×4` | `JobPrio=25`；`>=35GB` 非 MIG，`nextweek` | **未测量** |
| HTCondor Wave 3 (`submit_wave3_engines123_pilots.sub`) | `6` | `pilot_d1` (`5+4`), `pilot_b1` (`5+3`) (`s42..44`) | `128 × 1` (`128`) | `JobPrio=15`；`>=20GB bf16` | **未测量** |
| HTCondor Wave 2b (`submit_wave2b_p0b_16ep_ctrl.sub`) | `3` | `pilot_p0b_16ep` 等算力全像素对照 (`s42..44`) | `16 × 8` (`128`) | `JobPrio=10`；`49` 槽，`nextweek` | **未测量** |
| Kubeflow NVIDIA (`kf_nv_p0c_s42.yaml`) | `1` | `pilot_p0c_edmamba_pixjepa_s42` | `24×4 -> 32×4` | `H100 MIG 3g.47gb`（`47 GB bf16`） | **未测量** |
| Kubeflow AMD #1 (`kf_amd1_p0_clean_amd_s42.yaml`) | `1` | `p0_clean_8m_amd_fp16_s42`（精度隔离） | `128 × 1` (`128`) | `AMD MI100 32 GB`（ROCm `fp16`） | **未测量** |
| Kubeflow AMD #2 (`kf_amd2_pilot_c2_topodecay_amd_s42.yaml`) | `1` | `pilot_c2_topodecay_amd_fp16_s42`（精度隔离） | `128 × 1` (`128`) | `AMD MI100 32 GB`（ROCm `fp16`） | **未测量** |
| HTCondor Wave 4 (`submit_wave4_post_stage1_d2_tail.sub`) | `3` | `pilot_d2`（挂接冻结 `p0_clean_8m_s42..44`） | `64 × 1` (`64`) | 待 Wave 0 `8ep` 完成后提交 | **未测量** |

---

## 4. 阶段性结论

- **`[Fact]`**：Stage 341 `d6fba7a` 的性能落差与 MI100 溢出并非架构上限问题，而是 5 类可量化工程故障叠加所致（硅前端 100% 失活、Pre-RMSNorm 爆炸致 3/4 MoE 与 `z_iso/z_bulk/z_cal/desat` 集体塌缩、`±15 mm` PV 截断与 `-1650 mm` 冲击、`Front30` 采样饥饿、`fp16` 无保护溢出）。
- **`[Fact]`**：Gen6 v2 修复在本地 Tesla T4 `fp16` 真实 `r00 -> r11` 小样本拟合中全部健康指标恢复正常（`100%` 硅径迹激活、`si_enc L0 grad` 提升 `6,300×`、4/4 MoE 呈清晰对角分工、`h0=16.5`、`z_iso/z_bulk` 方差恢复 `1000×`、`CleanDAMPEDesat` 激活、`pilot_p0b` 300 步 `Front30 cond_BA3=67.74%` 领先质心 `+10.3 pp`、`pilot_c2` 100 步 `fp16` 零 `NaN`），并获独立终审 `audit-v2-final (#308)` 生产源码 `0` Blockers / `0` Majors 通过。
- **`[Hypothesis]`**：在完整 `r00:r01:r02`（`765k`, `--regime-oversample`）8–16 epoch 训练下，Gen6 v2 `p0_clean_8m` 将在剥离 `dbbdb51 f_late` 物理捷径的洁净物理基准上大幅超越归档故障基线 `12.54% Full T@1% / 9.64 mm F30 PV XY`，且全像素 `pilot_p0b/p0c/p0d` 将在 `Front30` 显著拉开与质心基线的物理分辨率差距（以实际集群评估为准）。

---

## 5. 下一步计划

1. 监控 `bigbird20.cern.ch`（26 项作业）与 Kubeflow `ml-prod/xcheng`（3/3 GPU）运行健康，确认零 Held、零 OOM、零 `NaN`、MoE 4/4 分工及硅梯度持续活跃（集群作业启动期间严禁推进 Git `HEAD`）。
2. 待 Wave 0 `p0_clean_8m_s{42,43,44}/stage1_final.pt` 产出后提交 Wave 4 `submit_wave4_post_stage1_d2_tail.sub`（3 项 `D-2` 作业）；Kubeflow AMD 槽位空出后依次接续 `kf_amd1_pilot_a_superjepa_phase0c_s42.yaml`、`kf_amd_pilot_beyond_123_amd_s42.yaml`、`kf_amd_pilot_b2_varsurprise_amd_s42.yaml`（严格维持 `*_amd_fp16_*` 精度隔离）。
3. 汇总全部完成作业的 `r10`（`Dev-Screen`）与 `r11`（`Dev-Val`）`eval_profile.json`，按 [05_controlled_experimental_roadmap.md](../roadmap/gen6/05_controlled_experimental_roadmap.md) §3.2 门禁执行配对显著性检验与 Stage G6-1 晋级裁决（全程保持 `r12` 封存零读取）。
