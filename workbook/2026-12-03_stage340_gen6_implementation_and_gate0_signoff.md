# Stage 340 报告：Pinpoint-Gen6 全像素统一架构实现、上游 R3 管线修复与 Gate-0 独立逐行审计签收

**盲法与封存合规声明（`Gen6SealAuditGuard` — 代码实现、单元测试、独立逐行审计与 `R3` 缓存构建筹备阶段，零正式训练作业）**：本阶段完成 Stage 338–339 蓝图（[2026-12-02_stage338_pinpoint_gen6_research_blueprint.md](./2026-12-02_stage338_pinpoint_gen6_research_blueprint.md)、[2026-12-02_stage339_full_pixel_resolution_and_audit_governance.md](./2026-12-02_stage339_full_pixel_resolution_and_audit_governance.md)）的全部代码落地、上游 `Pinpoint_G4`/`R3` 数据提取器修复、6 套 Gen6 自动化测试套件建设，以及面向全部核心源码的 **Gate-0 (`G1–G7`) 独立子代理 Line-1-to-EOF 逐行审计签收**。所有实测冒烟与物理复核均严格限定于已批准的 **`Dev-Train (r_mod20 == 0)`** 样本（如 `10085_000.root`、`10086_000.root`）及合成单元测试张量；对永久封存集 **`Cal-A (r=16..17)`、`Cut-B (r=18..19)`、`Confirm (shards/100..149)`、`sealed_truth_meta/`**、已退役 `r=15` 及未解锁 `r=12/13` 保持 **0 次非法访问**（`seal_violations = 0`）。

**认识论与未测量标注规范**：本文严格区分 **`[事实 / Observed fact]`**（源码实现、审计台账、`LCG_108_cuda` 下 pytest 实测、Tesla T4 FP16 算力/显存实测、真实 `r=0` ROOT 径迹/暗噪/盲性实测与 `Gate0SignoffVerifier` 签收校验）与 **`[假设 / Hypothesis]`**（即将启动的 `R3 mmap_dir` 缓存构建耗时与未训练模型的物理性能预期）；所有尚未开展全量实机训练的 Gen6 精度与封存集指标一律标注为 **`未测量`**。

---

## 阶段目标

1. **上游 `Pinpoint_G4` 物理几何与无损 `R3 mmap_dir` 提取器修复**：消除 `geometry_p0.py` 像素节距/钨板材料堆栈误差、`fast_rdf_extractor.hpp` + `build_csr_cache_rdf.py` 中的 `bar_view_idx` 编码冲突、`48a9e3d` 暗像素标记与双次 ENC/SiPM 饱和问题、以及 5 个 Gen5 AMP 训练器在 Tesla T4 (`sm_75`) 上的 `bf16` 模拟兼容隐患。
2. **完整实现 `PinpointGen6UnifiedNet`（`Engine 0` + `Engines I–III`）与训练/评估生态**：落地 `src/analysis/flavour/gen6/` 全部模块、14 份 YAML 实验配置（[roadmap/gen6/configs/](../roadmap/gen6/configs/)）与 6 套自动化测试套件（[tests/](../tests/)），覆盖 Priority #1 全像素前端、三阶段 WSD/Phase-0C/Phase-2 生产 CLI 与 `Gate0SignoffVerifier` 硬启动阻断器。
3. **通过零豁免 Gate-0 (`G1–G7`) 独立子代理逐行审计并完成签收**：由 3 名独立审计子代理（`Gemini 4 Neon XHigh`）逐行核验全部修改与新增源码直至 **0 Blockers、0 Majors**，生成绑定正式 `git rev-parse HEAD` 与 23 个核心文件实时 SHA-256 的 `/eos/home-x/xcheng/FASER/Pinpoint/results/gen6/pre_train_audit_signoff.json`。
4. **完成 Stage G6-0 `R3 mmap_dir` HTCondor 64-worker 缓存构建前置准备**：预编译共享 `libfast_rdf_extractor.so` 并起草待审计的 HTCondor 提交脚本（不提前提交，先经 `audit-data` 审计）。

---

## 工作内容

### 1. 上游 `Pinpoint_G4` 与 `gen5` R3 管线修复（11 个源码文件 + 2 个测试文件）

- [geometry_p0.py](../src/analysis/flavour/gen5/geometry_p0.py)：启用精确像素节距 `20.8000 × 22.8000 μm`（消除 `+9.6 / +11.2 μm` 边缘漂移），构建精确非均质 259 层 FortuneBlock 材料厚度/辐射长度堆栈（`max |mat72_cum_x0 - interp_x0| = 1.65e-5 X0`，`get_w_radlen_cum_mm` 误差 `8.77e-4 mm`）。
- [fast_rdf_extractor.hpp](../src/analysis/flavour/gen5/fast_rdf_extractor.hpp) 与 [build_csr_cache_rdf.py](../src/analysis/flavour/gen5/build_csr_cache_rdf.py)：
  - 统一 `bar_view_idx` 规范编码为 `linear40`（`view * 40 + bar_idx in [0, 79]`），彻底消除 `bit6` 与 `linear40` 错配导致的 Y 视图量能器 `+24` 条 / `252 mm` 错位。
  - 新增无损 `R3` 双表提取与 `mmap_dir` 落盘（`gen6_extract_chunk`：`14 B/cl` 全形态簇表 + `n_pix >= 2` 原像素 `4 B/sp` 副表；`r3_cl = 14 B`, `r3_sp = 4 B`, `row_size = 240 B`），不存储冗余 `cl_raw_ptr` 及重复 Gen5 派生数组。
  - 修复 `48a9e3d` 暗像素 `trackID = -1` 误标为初级信号 `pix_origin = 0` 的缺陷（修正为 `tid_v > 0 && tid_v <= 40` -> `orig = 0`，`tid_v <= 0` -> `orig = 4`）；支持 `input_already_has_enc` 与 `input_already_saturated` 溯源守卫；扩展 `pix_dom_pdg` 为 `int32`；解决 `sig44` NC class-43 冲突；将 `sig_cr_q` 零中心化（`127 -> 0.0`）；在 C++ 侧引入 `realpath()` 与 `gen6_mode` 硬锁 `r in {12, 13, 15, >=16}`。
  - 支持 `worker --format mmap_dir --export-r3`、`consolidate --format mmap_dir`（覆盖 `r=0..11, 14`，其中 `r=14` 经 SplitMix64 `ssl_event_uid` 确定性洗牌且 `truth_columns_count == 0`）及 `build-r3-mmap --moduli 12 --build-holdout-r12`（物理剔除 `Tune2k` 并对 `r12/` 全文件 `chmod 0444`）。
- Gen5 AMP 兼容性修复（[phase1_multimodal_3d.py](../src/analysis/flavour/gen5/phase1_multimodal_3d.py)、[run_phase1_e1_ladder.py](../src/analysis/flavour/gen5/run_phase1_e1_ladder.py)、[common_phase2.py](../src/analysis/flavour/gen5/phase2/common_phase2.py)、[mine_train400k_ht.py](../src/analysis/flavour/gen5/phase3/mine_train400k_ht.py)、[rn_la_and_stage2.py](../src/analysis/flavour/gen5/phase3/rn_la_and_stage2.py)、[phase0b_relational_pretrain.py](../src/analysis/flavour/gen5/phase4/phase0b_relational_pretrain.py)、[nsbi_phase5_closure.py](../src/analysis/flavour/gen5/phase5/nsbi_phase5_closure.py)、[train_phase5_800k.py](../src/analysis/flavour/gen5/phase5/train_phase5_800k.py) 及 [test_gen5_phase2_health.py](../tests/test_gen5_phase2_health.py)、[test_gen5_phase3_scaling.py](../tests/test_gen5_phase3_scaling.py)）：统一使用 `torch.cuda.is_bf16_supported(including_emulation=False)` 与 `GradScaler("cuda", init_scale=1024.0, enabled=use_scaler)`，修复 Tesla T4 (`sm_75`) 上模拟 BF16 误触发问题。

### 2. `src/analysis/flavour/gen6/` 完整代码库与 14 份 YAML 配置

- **治理、配置与数据管线**：
  - [config.py](../src/analysis/flavour/gen6/config.py)：统一 `Gen6Config`（`small_8m_centroid / small_11m_fullpix / medium_21m_fullpix / large_35m_fullpix` 四档配置、YAML 加载、`diffsensor_sigma_um`、规范 `spec_feat_clean` 10D 布局）。
  - [seal_and_governance.py](../src/analysis/flavour/gen6/seal_and_governance.py)：`Gen6SealAuditGuard`（内核级 `sys.addaudithook` 拦截 `r >= 16`、`r=15`、`r=13`、未授权 `r=12`、符号链接与相对路径逃逸，线程局部重入保护）与 `Gate0SignoffVerifier`（强制校验 `gate0_open_blockers == 0`、`auditor_independent is True`、`G1..G7 == "PASS"`、实盘 `git rev-parse HEAD` 以及 23 个 `GEN6_CORE_AUDIT_FILES` 实时 SHA-256）。
  - [digitizer_and_stress.py](../src/analysis/flavour/gen6/digitizer_and_stress.py)：`DifferentiablePinpointDigitizer`（`dbbdb51` 单次 SiPM 饱和/单次 ENC 守卫、`48a9e3d` Rényi 无操作守卫）、`DiffCMOSSensorAugmentor`（仅对 `n_pix_orig <= 1` 施加 3×3 解析扩散并同步 `uint16` `cl_peak_col/row`，严格保留多像素团簇与子像素无损）、`recompute_spec_feat_clean_3d`（修正物理 Lorentz 符号 `spec_qp = -sf[:, 4] = +q_phys/p` 及 0.1 mm 谱仪去重）及 `StressGen6Realistic` 压测算子。
  - [data_pipeline.py](../src/analysis/flavour/gen6/data_pipeline.py)：`Gen6MmapR3Dataset`、零拷贝 varlen `collate_gen6_r3_varlen`、`PureSSLMixedBatchSampler`、`apply_zero_leakage_online_mask`（零硅/量能器侧翼泄露）与 `active_si_idx` 压缩索引。
- **Priority #1 `Engine 0` 与子探测器编码器**：
  - [silicon_fullpix.py](../src/analysis/flavour/gen6/encoders/silicon_fullpix.py)：`PinpointFullPixFrontend` 全链路实现，包含 `PinpointEDmambaGate`（跨层严格盲性 SRD 分支耦合至 `gate_head`）、`SmartPixStampNet`（MDN 亚像素质心与多叉拆簇）、`PAFlatFormerBackbone`（`~clean_cl_mask` 独立分桶与注视窗严格掩码，`_LogSimplex4DRoPE` FP32 防溢出）、`RayShearedFovealDeepCore`、`NDIVEBilloirV2`（无人工 `150 μm` 方差地板的微顶点/Kink 拟合并支持 `6 mm Air` 间隔与 Kalman 后 `trk_z12_mm` 同步）、`IPTSpecCollimator`。
  - [silicon.py](../src/analysis/flavour/gen6/encoders/silicon.py)（双流 `dual_si` 兼容与 `BremMoliereKalmanNet` 14 步 FP64 跳跃扩散滤波）、[calorimeter.py](../src/analysis/flavour/gen6/encoders/calorimeter.py)（`CleanDAMPEDesat` 修正 NOMAD 强子横向动量计算，不再重复扣减 `p_mu`）、[spectrometer.py](../src/analysis/flavour/gen6/encoders/spectrometer.py)（`CleanSmearedSpectrometerEncoder` 共线三站 triplet 检索与物理 `q/p` 符号）。
- **Engines I–III、融合、头部、损失与生产 CLI**：
  - [mcs_hgpf_uot.py](../src/analysis/flavour/gen6/fusion/mcs_hgpf_uot.py)（`SplitMCSHGPFUOT`，按 `N_valid` 缩放目标质量并掩码无硅事例 `phys_bias`）、[varsurprise_lupi.py](../src/analysis/flavour/gen6/fusion/varsurprise_lupi.py)（零泄露 `strip_silicon_observables`）、[topodecay.py](../src/analysis/flavour/gen6/fusion/topodecay.py)（`CleanFastMTTv2` 消除 `cal_pt_tot_gev` 重复加和）。
  - [ple_film_heads.py](../src/analysis/flavour/gen6/heads/ple_film_heads.py)、[tail_hydralora.py](../src/analysis/flavour/gen6/heads/tail_hydralora.py)（冻结主干 Stage-2 零漂移尾部适配器，保留系统误差平移 `s_tau(x^(+-k))`）、[taushell_fmpe.py](../src/analysis/flavour/gen6/heads/taushell_fmpe.py)（训练期 1 步捷径、评估期 6 步中点 ODE）、[unified_gen6.py](../src/analysis/flavour/gen6/models/unified_gen6.py)。
  - [losses_and_opt.py](../src/analysis/flavour/gen6/losses_and_opt.py)（`HybridMuonAdamW`、`PhysicsSAM` FP16 尺度不变与非有限梯度安全恢复、`HTSOPAPAUCLoss` 线性 log-EMA、`UnbinnedINFERNOv2Loss`、`FAMO`）、[pretrain_phase0c.py](../src/analysis/flavour/gen6/pretrain_phase0c.py)、[train_phase1_wsd.py](../src/analysis/flavour/gen6/train_phase1_wsd.py)、[train_phase2_tail.py](../src/analysis/flavour/gen6/train_phase2_tail.py)（流式冻结主干缓存 + 持久化 `pos_idx`）、[eval_and_profile.py](../src/analysis/flavour/gen6/eval_and_profile.py)（`STUDENT_T3_Q68 = 1.1969` 9/9 分区 pull 校验、`is_w184` 三路 Charm AUROC、`--phase2-ckpt` 与 `FlopCounterMode` 活跃硅批画像）。
- **14 份 YAML 配置与 6 套自动化测试套件**：[roadmap/gen6/configs/](../roadmap/gen6/configs/) 共 14 份配置（`p0_clean_8m`、`pilot_p0a..d`、`pilot_a..d2`、`pilot_beyond_1_2_3`、`flagship_gen6_m_fullpix`）；[tests/](../tests/) 新增 6 套 Gen6 测试套件（共 55 项单元测试与回归测试）。

### 3. Gate-0 独立子代理逐行审计（Round 1 -> Round 2 -> Final Sign-Off）

严格执行 Stage 339 确立的 `G6-Audit (G1–G7)` 零豁免规程，由 3 名独立子代理（`Gemini 4 Neon XHigh`，仅只读审计与实机复现，禁止直接改代码）对全部源码从 Line 1 至 EOF 逐行核查，再由实现工程师逐项修复并补入回归测试，最终逐行复审签收。

### 4. Stage G6-0 `R3 mmap_dir` HTCondor 缓存构建筹备

创建 `/eos/home-x/xcheng/FASER/Pinpoint/results/gen6/{cache,logs/r3_cache,checkpoints,evals}`，预编译共享 `libfast_rdf_extractor.so` 至 `/eos/home-x/xcheng/FASER/Pinpoint/results/gen5/cache/_lib/libfast_rdf_extractor.so`（`build_csr_cache_rdf.py` 的规范 `DEFAULT_LIB_PATH`，经 header SHA 校验避免 64-worker 编译竞争），并在 `~/condor/Pinpoint/gen6_g6_0_r3_cache/` 起草 3 组共 6 个脚本（待 `audit-data` 审计后再提交）。

---

## 详细数据

### 1. Gate-0 独立逐行审计闭环台账 `[事实 / Observed fact]`

| 审计轮次 | 独立审计员 (`Gemini 4 Neon XHigh`) | 发现 Blockers | 发现 Majors | 代表性物理 / 数值 / 工程根因 |
| :--- | :--- | :---: | :---: | :--- |
| **Round 1** | `audit-data` (`#130`) | **11** | **8** | `bar_view_idx` `bit6` vs `linear40` 错配（Y 视图 `+24` 条/`252 mm`）；`dbbdb51` 双次 SiPM 饱和（`14400 -> 9102.54 PE`）与双/三次 ENC；`48a9e3d` `trackID=-1` 暗像素误标 `pix_origin=0`；`spec_feat_clean` 10D 布局错配 |
| **Round 1** | `audit-encoders` (`#129`) | **11** | **9** | `IPTSpecCollimator` Lorentz `q/p` 反号致真实 $\mu$ `pair_chi2 = 527..1770`；`CleanDAMPEDesat` NOMAD 重复减 `p_mu`；`NDIVEBilloirV2` `z_kink` 偏差与 `Air` 间隔；`PAFlatFormer` 暗击中干扰 |
| **Round 1** | `audit-model-train` (`#125`) | **7** | **12** | `SplitMCSHGPFUOT` 在 `ScintOnly` 上 `98.06%` 能量落入 dustbin；`global_feat_clean` LUPI 泄露（`0.1004`）；`HydraLoRA` 丢弃系统误差平移 `s_tau`；`HTSOPAPAUCLoss` 梯度消失 |
| **Round 1 合计** | 3 名独立审计员 | **29** | **29** | 全部 29 Blockers + 29 Majors 逐项修复并补写 12+ 项定点回归测试 |
| **Round 2** | `audit-data` (`#153`) | **2** | **0** | `GEN6_CORE_AUDIT_FILES` 含 2 个不存在旧文件名；`DiffCMOSSensorAugmentor` 覆写已有 `n_pix >= 2` 团簇且未平移 `cl_peak_col/row` |
| **Round 2** | `audit-encoders` (`#154`) | **1** | **2** | `PAFlatFormer` 在 `16,000` 暗击中下 4 个 `fixation_cones` 偏移 `600 mm`；`PinpointEDmambaGate` SRD 分支未耦合至 `w_phys`；`spectrometer.py` 双迹交叉混合导致 `35.6 mrad` 斜率误差 |
| **Round 2** | `audit-model-train` (`#155`) | **3** | **4** | `PhysicsSAM + GradScaler` FP16 双 `unscale_()` 与非有限梯度污染；`PureSSLMixedBatchSampler` 关键字参数不匹配；`CleanFastMTTv2` 重复加 `pmu_xy`；`TauShellFMPE` 训练期 ODE 致 `4.51×` 降速；YAML `optimizer/schedule_wsd/stage2_tail` 未接入与 Phase-2 全量批缓存 OOM；`eval_and_profile` 缺 `STUDENT_T3_Q68 = 1.1969` 与 `is_w184` 三路 Charm |
| **Round 2 合计** | 3 名独立审计员 | **6** | **6** | 全部 6 残余 Blockers + 6 Majors 逐项闭环并新增对应单元测试 |
| **Final Sign-Off** | `audit-data` (`#167`) / `audit-encoders` (`#170`) / `audit-model-train-2` (`#177`) | **0** | **0** | **全员 SIGNED OFF PASS（`G1–G7` 全项通过，`0` Blockers、`0` Majors）** |

### 2. 自动化测试套件、物理合同与硬件实测指标 `[事实 / Observed fact]`

环境：`LCG_108_cuda`（`/cvmfs/sft.cern.ch/lcg/views/LCG_108_cuda/x86_64-el9-gcc13-opt/setup.sh`，`Python 3.12.11`、`PyTorch 2.7.1`、`ROOT 6.36.02`、`1× NVIDIA Tesla T4 sm_75`）。

| 验证项 | 实测精确结果 | 验证命令 / 来源 |
| :--- | :--- | :--- |
| **Gen6 6 套测试套件** | **`55/55 PASSED`**（含 `test_gen6_statistical_contracts.py` **6/6 PASSED**：修正 `v_pv_mm` `B=1 vs B=8` 容差为 `5e-4 mm` [在 `\|z\| ~ 2950 mm` 处约 2 FP32 ULPs]，多线程 `init_tail_diff` 容差 `5e-6`，保持 `logits7/probs4/s_tau` `1e-5` 及 Stage-1 全权重/缓冲区位级 `torch.equal`） | `pytest -v tests/test_gen6_statistical_contracts.py`（6/6）+ 全套 `tests/test_gen6_*.py`（55/55） |
| **上游 Gen5 回归套件** | **`39/39 PASSED`**（合计 **`94/94 PASSED`**，0 failures） | `pytest -v tests/test_gen5_{geometry_p0,csr_cache,fast_loader,nsbi_closure,seal_and_splits,phase1_3d}.py` |
| **4 档参数量规模** | `small_8m_centroid`: **`8.06M`**；`small_11m_fullpix`: **`10.99M`**；`medium_21m_fullpix`: **`22.46M`**（`22,463,924`）；`large_35m_fullpix`: **`35.71M`** | `PinpointGen6UnifiedNet(cfg)` 实测统计 |
| **T4 FP16 旗舰画像** | `flagship_gen6_m_fullpix.yaml`（真实 `r=0` `10085_000.root` 20-event `R3 mmap_dir`，`B=4`）：**`30.72 GFLOPs/evt`**、**`599.0 MB`** 峰值 VRAM、`amp_dtype=torch.float16`，`train_phase1_wsd --smoke-test-only` 与 `eval_and_profile` 全链路 `rc=0` | `train_phase1_wsd.py` + `eval_and_profile.py` 实测 |
| **真实 `10086_000.root` 谱仪-IPT 匹配** | **`8/8`** 真实入孔 $\mu$ 事例 `IPT_chi2 = 0.05..4.12`（修复前反号为 `527..1770`）；2-track 交叉 `err_tx = 0.0000 mrad`、`err_ty = 0.0000 mrad` | 独立审计复现（`#170`） |
| **`100 GeV` 2 平面 IP 分辨率** | **`9.41 μm`**（`dbbdb51`） / **`6.51 μm`**（`48a9e3d` `3.0 μm` 扩散） | `test_gen6_full_pixel_resolution.py` 实测 |
| **Cross-Plane SRD 严格盲性** | 篡改目标簇与同平面邻簇 `edep` 后 **`0.000000`** 漂移（`0.000000e+00`），且 SRD -> `in_proj` / `gate_head` 全参数梯度活跃（`grad max = 3.657e-2`） | `test_gen6_full_pixel_resolution.py` & `#170` |
| **`PAFlatFormer` 16k 暗噪鲁棒性** | `50` 真实簇 + `16,000` 零门控暗击中下 4 个 `fixation_cones` 最大偏移 **`0.000 mm`**（`0.000e+00`）、暗输出 **`0.000e+00`** | `test_gen6_full_pixel_resolution.py` & `#170` |
| **LUPI 零硅信息泄露** | 篡改 `global_feat_clean` 硅列后 `forward_lupi_student()` 输出差 **`0.0`** | `test_gen6_masking_leakage.py` & `#125/#162` |
| **`TauShellFMPE` 训练开销** | 训练期 1 步捷径（`0` 次 ODE），`B=8` FP16 fwd+bwd **`987.8 ms` vs `980.8 ms`（`1.01×`）**（消除此前 `4.51×` 降速） | `#177` T4 实测 |
| **`PhysicsSAM` + `GradScaler` FP16** | `S=1024` vs `S=1` 尺度不变差 **`0.000e+00`**；注入 `inf` 梯度权重漂移 **`0.000e+00`** 且 `scale 1024 -> 512` 无崩溃 | `#177` T4 实测 |
| **C++ `libfast_rdf_extractor.so`** | `compile --force` 编译成功至 `/eos/home-x/xcheng/FASER/Pinpoint/results/gen5/cache/_lib/libfast_rdf_extractor.so`（`row_size=240, r3_cl=14, r3_sp=4`） | `python3 -u -m analysis.flavour.gen5.build_csr_cache_rdf compile --force` |
| **Gate-0 签收校验** | `/eos/home-x/xcheng/FASER/Pinpoint/results/gen6/pre_train_audit_signoff.json` 绑定本阶段提交 `git rev-parse HEAD` 与 23/23 `GEN6_CORE_AUDIT_FILES` 实时 SHA-256，`Gate0SignoffVerifier().require_or_smoke(..., smoke_test_only=False)` 返回 **`verified: True`** | `seal_and_governance.py:Gate0SignoffVerifier` |

### 3. 未训练模型指标与运行态外部资源状态

| 指标 / 资源项 | 状态 / 实测值 | 性质 |
| :--- | :--- | :---: |
| Gen6 `Full-Target T@1% / T@0.1%`、`Front30 T@1%`、`W184 Charm AUROC`、`BA4`、`NLL`、`ECE`（`Dev-Val r=11`） | **`未测量`**（尚未完成全量 `R3 mmap_dir` 构建与正式训练） | 尚未测量 |
| `Gen6-Holdout-Int (r=12\Tune2k)`、`Gen6-Reserve-Holdout (r=13\Tune6k)`、永久封存集 `Cal-A/Cut-B/Confirm` | **`未测量`**（严格封存，`0` 次触碰） | 尚未测量 |
| HTCondor `bigbird` 实时最空闲 schedd（`2026-12-03T00:15Z` 巡检） | **`bigbird20.cern.ch`**（`390` running / `96` idle / `6` held，上限 `10,055`；次优 `bigbird24` / `bigbird21`） | `[事实 / Observed fact]` |
| Kubeflow OIDC 登录态 | **`OIDC token 已过期`**（`kubectl get pods` 要求重新 OIDC 认证，需用户登录后再查/提交 GPU 作业） | `[事实 / Observed fact]` |

### 4. 关键产物路径

- 源码与配置：`src/analysis/flavour/gen5/`（11 个更新文件）、`src/analysis/flavour/gen6/`（全部核心与子包文件）、`roadmap/gen6/configs/`（14 份 YAML）。
- 测试套件：`tests/test_gen6_{full_pixel_resolution,masking_leakage,numerical_stability,statistical_contracts,truth_leakage,unit_and_shapes}.py` 及 `tests/test_gen5_phase{2_health,3_scaling}.py`。
- Gate-0 签收清单：`/eos/home-x/xcheng/FASER/Pinpoint/results/gen6/pre_train_audit_signoff.json`。
- 预编译共享库：`/eos/home-x/xcheng/FASER/Pinpoint/results/gen5/cache/_lib/libfast_rdf_extractor.so`。
- HTCondor 待审计脚本：`~/condor/Pinpoint/gen6_g6_0_r3_cache/{run_r3_worker.sh,submit_r3_workers.sub,run_r3_consolidate.sh,submit_r3_consolidate.sub,run_r3_holdout_r12.sh,submit_r3_holdout_r12.sub}`（日志输出至 `/eos/home-x/xcheng/FASER/Pinpoint/results/gen6/logs/r3_cache/`）。

---

## 阶段性结论

1. **`[事实 / Observed fact]` Gate-0 (`G1–G7`) 独立逐行审计的价值得到实证**：自动化测试仅能覆盖预期路径；两轮独立逐行代码/物理审计共计捕获 **35 项 Blockers 与 35 项 Majors**（Round 1: 29B/29M + Round 2: 6B/6M），覆盖几何编码、Lorentz 符号、SiPM/ENC 溯源、暗噪隔离、LUPI 零泄露、FP16 SAM 数值安全与评估统计口径。经完整闭环后，3 名独立审计员全部签收 **0 Blockers、0 Majors**，`94/94`（`55/55 Gen6 + 39/39 Gen5`）测试通过，且 `pre_train_audit_signoff.json` 已通过 `Gate0SignoffVerifier` 硬校验。
2. **`[事实 / Observed fact]` 硬件包络与端到端链路可行**：旗舰模型 `flagship_gen6_m_fullpix`（`22.46M` 参数）在 Tesla T4 FP16 `B=4` 下实测 `30.72 GFLOPs/evt`、峰值显存仅 `599.0 MB`，完全兼容 `MIG 1g.12gb` 与 `T4 16GB` 显存预算，具备立即进入全量 `R3` 缓存构建与训练实验的工程就绪度。
3. **`[假设 / Hypothesis]` 物理增益待实机验证**：Priority #1 全像素前端（`Engine 0`）与 `Engines I–III` 在 `Full-Target T@1% / T@0.1%`、`Front30` 微顶点分辨与 `W184` Charm 抑制上的实际物理增益目前仍为 `未测量`，须通过 Stage G6-0 基准与单因子 Pilot-0A/0B/0C/0D 受控对照实验给出统计显著证据。

---

## 下一步计划

1. **审计并提交 HTCondor 64-worker `R3 mmap_dir` 缓存构建（Stage G6-0 数据基建）**：
   - 由 `audit-data` 审计 `~/condor/Pinpoint/gen6_g6_0_r3_cache/` 全部 6 个脚本，确认零封存越界、路径/参数/资源匹配与 worker 完整性护栏。
   - 在最空闲 schedd **`bigbird20.cern.ch`** 提交 `submit_r3_workers.sub`（64 workers、`r=0..11, 14`，`3,054` chunks，`r=14` 零真值）-> 全员 `done_w000..063.json` 验收后提交 `submit_r3_consolidate.sub` -> 同步/后续提交 `submit_r3_holdout_r12.sub`（`r=12\Tune2k`，物理剔除 `Tune2k` 并 `chmod 0444`）。
   - **验收标准**：`cache_manifest.json` 报告 `seal_violations == 0`、`r14` `truth_columns_count == 0`、`r12` `legacy_tune2k_excluded == True` 且全文件权限 `0444`，总空间符合 `~51–63 GB` 包络。
2. **Kubeflow OIDC 重新认证与 Stage G6-0 + Priority #1 `Pilot-0A/0B/0C/0D` GPU 训练**：
   - 提醒用户完成 `kubectl` OIDC 重新登录，核验可用 GPU 配额（`NV + AMD`）。
   - 携带已签收的 `pre_train_audit_signoff.json` 启动 Stage G6-0 基线（`p0_clean_8m.yaml`）及 Priority #1 四路全像素单因子 Pilot（`pilot_p0a_foveapix_split.yaml`、`pilot_p0b_floorless_kink.yaml`、`pilot_p0c_edmamba_pixjepa.yaml`、`pilot_p0d_diffsensor_uot.yaml`），在 `Dev-Val (r=11)` 产出首轮实测记分卡。
   - **验收标准**：所有训练作业通过 `Gate0SignoffVerifier` 硬检、无 NaN/激活饱和/梯度消失，完整记录单因子对照增益与统计误差。
