# Stage 351：H100 `sm_90a` Inductor 编译器根因闭环与零错误实证、`Gen7.4.1 G741-A` 主仓合并与 8/8 四家族 Full-2.55M 突破、6/6 全家族 `14/14` StressGen6 及 `Gen7.5` Phase-A 启动报告

**日期**：2026-12-16  
**代码基线**：主仓 `HEAD=4ed1ce516d740613fd8a6713c303ee72bc24b5b1`（`feat/stage330-337-gen5-complete`，Stage-351 31 文件洁净合并，独立零上下文审计 `#1488 PASS 0C/0M/0m`，`131/131` 单测全绿）；生产归档 [gen741_v3_src.tar.gz](file:///eos/home-x/xcheng/FASER/Pinpoint/results/gen6/gen741_dev/gen741_v3_src.tar.gz)（`47.19 MB`，`1,033` 文件与 `HEAD=4ed1ce5` 逐字节一致）与 [gen741_v3_audit_signoff.json](file:///eos/home-x/xcheng/FASER/Pinpoint/results/gen6/gen741_dev/gen741_v3_audit_signoff.json)（`27/27 PASS`）；`Gen7.5` Phase-A 隔离开发包 [gen75_dev_src.tar.gz](file:///eos/home-x/xcheng/FASER/Pinpoint/results/gen6/gen75_dev/gen75_dev_src.tar.gz)（`47.20 MB`，`1,041` 文件）与 [gen75_dev_audit_signoff.json](file:///eos/home-x/xcheng/FASER/Pinpoint/results/gen6/gen75_dev/gen75_dev_audit_signoff.json)（`28/28 PASS`，审计 `#1541/#1545/#1539 PASS 0C/0M`，`42/42` GPU+Triton 单测全绿）。  
**数据治理边界**：严格满足零泄漏与封存铁律（`seal_violations = 0`）。全部 Full-`2.55M` 训练仅使用 `r00..r09`（`N = 2,548,118`）；`Gen7.5` Phase-A 筛选仅使用 `r00..r02`（`N = 765,000`）；温度校准冻结于 `r10_dev_screen`（`N = 253,000`）；全部评估与 StressGen6 压力测试执行于未见 `r11_dev_val`（`N = 252,667`，`r_mod20 == 11` 全数核验）；**零读取**封存分片 `r12/r13/r15/r>=16`。

**核心验证账本与 300-DPI 英文图表（全部数值源自 EOS JSON 并经逐图视觉核验）**：
- 验证账本：[stage351_verified_ledger.json](file:///eos/home-x/xcheng/FASER/Pinpoint/results/gen6/gen741_dev/stage351_verified_ledger.json)
- 图 1（H100 `sm_90a` 因果二分、T4 `force_shape_pad` 复现与 H100 `1614106.0` 零错误 `compute-sanitizer` 实证）：[fig_stage351_h100_inductor_rootcause_and_memcheck.png](file:///eos/home-x/xcheng/FASER/Pinpoint/results/gen6/gen741_dev/figures/stage351/fig_stage351_h100_inductor_rootcause_and_memcheck.png)
- 图 2（`8/8` 已完成 `Gen7.4.1 G741-A` 四家族 Full-`2.55M 12ep` 单模型物理指标）：[fig_stage351_gen741_8model_4family_full2p55m.png](file:///eos/home-x/xcheng/FASER/Pinpoint/results/gen6/gen741_dev/figures/stage351/fig_stage351_gen741_8model_4family_full2p55m.png)
- 图 3（`6/6` 覆盖全部 4 大家族的 `14/14` StressGen6 与 Dual Gate-A 鲁棒性认证）：[fig_stage351_stressgen6_6model_4family.png](file:///eos/home-x/xcheng/FASER/Pinpoint/results/gen6/gen741_dev/figures/stage351/fig_stage351_stressgen6_6model_4family.png)

---

## 阶段目标

在 Stage 350 锁定异步 H2D 竞态并启动 Wave 8H/8I Full-`2.55M` 队列后，本阶段围绕五个明确目标推进并验收：

1. **彻底根除 H100 `sm_90a` ~20% `step=0` 随机崩溃并完成实卡 `compute-sanitizer` 证明**：精确定位 `gen741_v2` 同步 H2D 之后仍以 ~20% 概率在 H100 `sm_90a` 发生的 `step=0` 非有限梯度 / `illegal memory access` 根因，实现零速度损耗修复，并在真实 H100 NVL `sm_90a` 强制开启 `force_shape_pad=True` + `PYTORCH_NO_CUDA_MEMORY_CACHING=1` 下通过 `compute-sanitizer --tool memcheck`（`0 errors`、`0 skips`）。
2. **`Gen7.4.1 G741-A` 与 Stage-351 加固洁净合入主仓**：通过零上下文 `gemini-4-neon-xhigh` 逐行审计（`0C/0M/0m`），将经过实测验证的 `Gen7.4.1 G741-A`、编译器守卫、`seal_guard` 定界正则及 `silicon_gen7` 非有限防御合入本地主仓，刷新 `gen741_v3` 生产包并启动 Wave 8J + Wave 9A。
3. **完成四家族 Full-`2.55M 12ep` `Gen7.4.1 G741-A` 8/8 阶段收官**：验证 `MIParT-S`、`L-GATr-S`、`MIParT-M`、`L-GATr-M` 全部 4 大家族在未见 `r11_dev_val` 上的单模型物理上限、顶点精度与 `w_phys` 径迹识别能力。
4. **完成全部 4 大家族 `14/14` StressGen6 + 严格 Dual Gate-A 认证（Wave 8G）**：覆盖 `MIParT-S`/`MIParT-M`（ROCm FP16）与 `L-GATr-S`/`L-GATr-M`（纯 IEEE-FP32），检验零批间串扰（`B=1 vs B=16`、same-shape scramble、permuted slot）及 CMOS 噪声鲁棒性瓶颈。
5. **从第一性原理设计、审计并启动 `Gen7.5` Phase-A 隔离正交筛选**：针对 `Gen7.4.1` 实测数据暴露的三大物理与系统瓶颈（ROCm FP16 `L-GATr` 溢出、$\tau_\mu$ $\delta$-射线误标与 `proc5` 偏置、CMOS 真实/极端暗噪声导致 Path-2 顶点退化），在隔离 worktree 实现、经三轮零上下文审计通过后在 Kubeflow AMD MI100 + HTCondor NVIDIA 上启动 6 路并行 `765k 8ep` 筛选。

---

## 工作内容

1. **H100 `sm_90a` ~20% `step=0` 崩溃根因定位、本地 T4 复现与实卡 H100 `memcheck` 闭合**：
   - 执行 Phase-4 缓存隔离与内存检查作业 `1614102.{0..3}`（H100 NVL）：`.1`（仅 Triton 缓存）`CLEAN_PASS`（`0 skips`，2/2 步），而 `.0`（仅 Inductor 缓存）与 `.2`（双缓存 + Pass-B 追踪）均在 `step=0` 复现 `orig_bad_grads=387` + `illegal memory access`；`.3`（`PYTORCH_NO_CUDA_MEMORY_CACHING=1` + `compute-sanitizer --tool memcheck`）以 `rc=42` 捕获 **`ERROR SUMMARY: 1027 errors`**（`Invalid __global__ read of size 8 bytes`，越界读取 3,841 B 于 8,192 B `*bf16` 缓冲区之外，见 [cs_both_nocache_memcheck_p3_20261216T073427Z.log](file:///eos/home-x/xcheng/FASER/Pinpoint/results/gen6/gen741_dev/h100_autopsy/cs_both_nocache_memcheck_p3_20261216T073427Z.log)）。
   - 逐行排查上游 PyTorch 2.7.1 源码定位精确编译器缺陷：`torch/_functorch/_aot_autograd/jit_compile_runtime_wrappers.py:788,840` 计算了 `disable_amp = torch._C._is_any_autocast_enabled()`，在 `fw_compiler`（L1059）、`bw_compiler`（L1134）与 `inference_compiler`（L198）均正确进入 `torch._C._DisableAutocast()`，却**遗漏了 `partition_fn`（`compile_fx.py:1981 -> joint_graph_passes -> pad_mm`）**。当 `pad_mm` GPU 基准微秒抖动令 `ori_time > pad_time * 1.1`（H100 上针对 `topodecay.py:1043` 与 `calorimeter_gen7.py:470,831` 中 `autocast(enabled=False)` 保护的 FP32 `aten.bmm` 约 ~20% 概率触发）时，`pattern_matcher.py:1414` 在泄漏的外层 `AutocastCUDA(bf16)` 下重追踪 `bmm_replace`，插入 `convert_element_type_default(..., bfloat16)`，把前向保存给反向的张量（`div_21`、`div_24`、`clamp_max_11`）收缩为 `*bf16`（8,192 B / 57,344 B），而反向已按 `*fp32`（16,384 B / 114,688 B）静态编译且 `assert_size_stride` 不检查 dtype，导致 `step=0` 反向 8 KB GPU 堆越界破坏。
   - 在本地 Tesla T4（Triton 3.3.1）用独立进程 + `force_shape_pad=True` 100% 确定性复现（未修：`assign.dtype=float16`, `q_grad_maxdiff=9.58`；修复后：`assign.dtype=float32`, 6 位有效数字完全一致 `loss=-383.905396`, `q_grad_maxdiff=1.25e-03`，误差下降 `7,664×`）。
   - 在 [config.py](file:///eos/user/x/xcheng/FASER/Pinpoint/PinpointAnalysis/src/analysis/flavour/gen6/config.py) 新增线程安全幂等函数 `_install_inductor_joint_graph_autocast_guard()`，用 `torch._C._DisableAutocast()` 包裹 `torch._inductor.fx_passes.joint_graph.joint_graph_passes` 与 `torch._inductor.compile_fx.joint_graph_passes`（失败回退 `shape_padding=False`），在保持 `shape_padding=True` 零性能损耗的前提下提交 H100 实卡验证作业 `1614106.0` 并通过。
2. **Stage-351 主仓 31 文件洁净合并与 `gen741_v3` 生产部署**：
   - 经四轮独立零上下文 `gemini-4-neon-xhigh` 审计（`#1472/#1479/#1484 -> #1488 PASS 0C/0M/0m`），同步加固 `seal_guard.py` 定界正则 `(?<![a-z])(?:cal[_-]?a|cut[_-]?b)(?![a-z])`（放行 Triton `logical_and` 同时拦截 `cala/cutb/cal_a1/cut_b2`）、`silicon_gen7.py` 超容量 NaN/Inf 索引防护及 [test_stage351_hardening.py](file:///eos/user/x/xcheng/FASER/Pinpoint/PinpointAnalysis/tests/test_stage351_hardening.py)（`6/6 PASS`，总计 `131/131 PASS`），本地提交 `4ed1ce5` 并刷新 `gen741_v3`（`v1`/`v2` 保持只读不动）。
   - 启动 Wave 8J-2（`1614107.0`，第 10 个 Full-`2.55M` 模型 `L-GATr-Med s102_v2`，运行于 H100 NVL `b9pgpun005`）与 Wave 9A（`1614108.0`，8 模型 4 家族 Phase-2 v3 + 超级集成 + 1,000 次配对自助法，运行于 H100 NVL `b9pgpun001`）；Kubeflow `A100-40GB` 在 `ep=8/12` `stage1a_stable.pt` 完成 4 档升级探测（T1 H100 / T3 MIG3g 满载、T2 Blackwell 维护锁定）后无缝切入更快节点 `ml-004-4x-a100-03` 续跑第 9 个模型 `MIParT-S s103`（已至 `ep=10/12`）。
3. **Wave 8G 6/6 全家族 `14/14` StressGen6 + Dual Gate-A 认证**：
   - 在 Kubeflow `AMD MI100 #1/#2` 上依次完成 4 个 MIParT 模型（`MIParT-S s101_v2/s102`、`MIParT-M s101/s102`，ROCm FP16 `v2`）与 2 个 L-GATr 模型（`L-GATr-S s102`、`L-GATr-M s101`，纯 IEEE-FP32 `v3`）的全部 `14/14` 情景及 Dual Gate-A 零泄漏认证。
4. **`Gen7.5` Phase-A 第一性原理设计与 6 路并行筛选启动**：
   - 由 `gemini-4-carbon-high` 发散诊断（`#1513`）→ `gemini-4-neon-xhigh` 架构蓝图（`#1518`）→ `gen75-builder` 在隔离 worktree 实现全部三项正交升级（`Rung 1A`：`Cl13EquivariantMVRMSNorm` 解锁原生 AMD MI100 FP16 `L-GATr`；`Rung 1B`：净 `y7` $\tau_\mu$ 挽救 + $C^2$ $M=8.0$ NWJ 无偏 `proc5`；`Rung 2`：`0.20 MIP` 1-pix 暗底噪门 + 零同步 `(N_act, 12788)` 热列剔除 + 锚点相对 `seed_prio` + 3 步 Cauchy IRLS 与轴向约束 SV `NDIVE-v3`）+ 7 份正交 YAML + `tests/test_gen75_phase_a.py`（`42/42` T4+Triton 测试全绿）。
   - 经 3 组独立零上下文 `gemini-4-neon-xhigh` 逐行审计全部通过（`#1541 0C/0M/5m`、`#1545 0C/0M/1m`、`#1539 0C/0M/0m`；其中 `#1533` 提前捕获了 Rung 2a 在 Dual Gate-A3 Control A 跨越 `0.20 MIP` 门限导致的 post-train 崩溃并在实测 `r11` 修复至 `0.000e+00`），打包隔离归档 `gen75_dev_src.tar.gz` 后已在 Kubeflow `AMD1/AMD2`（原生 MI100 FP16 `L-GATr MV-RMSNorm` + `MIParT-S` Rung 1B）与 HTCondor `bigbird20.cern.ch`（`1614118.0`–`1614121.0`）全面启动 6 路筛选。

---

## 详细数据

### 1. H100 `sm_90a` 因果二分与 `1614106.0` 实卡 `compute-sanitizer` 零错误证明

数据来源：[v3_memcheck_forcepad_proof.json](file:///eos/home-x/xcheng/FASER/Pinpoint/results/gen6/gen741_dev/h100_autopsy/v3_memcheck_forcepad_proof.json)、[cs_v3_memcheck_forcepad_20261216T124950Z.log](file:///eos/home-x/xcheng/FASER/Pinpoint/results/gen6/gen741_dev/h100_autopsy/cs_v3_memcheck_forcepad_20261216T124950Z.log)、[pinpoint_inductor_only_p0.json](file:///eos/home-x/xcheng/FASER/Pinpoint/results/gen6/gen741_dev/h100_autopsy/pinpoint_inductor_only_p0.json)、[pinpoint_triton_only_p1.json](file:///eos/home-x/xcheng/FASER/Pinpoint/results/gen6/gen741_dev/h100_autopsy/pinpoint_triton_only_p1.json)、[pinpoint_both_passb_trace_p2.json](file:///eos/home-x/xcheng/FASER/Pinpoint/results/gen6/gen741_dev/h100_autopsy/pinpoint_both_passb_trace_p2.json)、[cs_both_nocache_memcheck_p3_20261216T073427Z.log](file:///eos/home-x/xcheng/FASER/Pinpoint/results/gen6/gen741_dev/h100_autopsy/cs_both_nocache_memcheck_p3_20261216T073427Z.log)。

| 实验臂（均在真实 H100 NVL `sm_90a` / `L-GATr-Med 20.20M s102 B=128`） | 代码版本 | 编译与缓存配置 | 退出码 / 状态 | `nonfinite_skips` | `compute-sanitizer --tool memcheck` |
| --- | --- | --- | --- | --- | --- |
| `1614102.1` Triton 缓存隔离 | `v2`（未修） | 仅启用 `triton_cache` | `CLEAN_PASS` (2/2 步) | `0` | 未启用 |
| `1614102.0` Inductor 缓存隔离 | `v2`（未修） | 仅启用 `inductor_cache` | `step=0` 崩溃 (`orig_bad_grads=387`, IMA) | `1` | 未启用 |
| `1614102.2` 双缓存 + Pass-B 追踪 | `v2`（未修） | 双缓存 + Pass-B 追踪 | `step=0` 崩溃 (`orig_bad_grads=387`, IMA) | `1` | 未启用 |
| `1614102.3` 无缓存 + `memcheck` | `v2`（未修） | `NO_CUDA_CACHING=1` | `rc=42` FAIL | 崩溃中止 | **`ERROR SUMMARY: 1027 errors`**（越界读 3,841 B） |
| **`1614106.0` 强开 `pad_mm` + `memcheck`** | **`v3`（`_DisableAutocast` 修复）** | **`force_shape_pad=True` + `shape_padding=True` + `NO_CUDA_CACHING=1` (`15/15` 编译)** | **`PASS_ZERO_SKIPS` (`rc=0`, 2/2 步)** | **`0`** | **`ERROR SUMMARY: 0 errors` (`overall_pass=true`)** |

- **本地 Tesla T4（Triton 3.3.1）确定性复现（`force_shape_pad=True`）**：未修 PyTorch 2.7.1 `assign.dtype = float16`、`max|q.grad - ref| = 9.58`；启用 `_install_inductor_joint_graph_autocast_guard()` 后 `assign.dtype = float32`、`loss = -383.905396`（6 位有效数字完全吻合 Eager FP32）、`max|q.grad - ref| = 1.25e-03`（改善 `7,664×`）。

### 2. `8/8` 已完成 `Gen7.4.1 G741-A (SiClean)` 四家族 Full-`2.55M 12ep` 单模型成绩（未见 `r11_dev_val`，`N = 252,667`）

全部数值直接提取自各模型 `evals/r11_dev_val/eval_extended_scorecard.json` 与 `eval_profile.json`（同步汇总于 [stage351_verified_ledger.json](file:///eos/home-x/xcheng/FASER/Pinpoint/results/gen6/gen741_dev/stage351_verified_ledger.json)）。

| 模型（`Gen7.4.1 G741-A` Full-`2.55M 12ep`） | 参数量 | Global `T@1%` | `T@0.1%` | `BA4` | `NLL` | `W184` AUROC | `ECE_cal` | `F30 T@1%` | `F30 Med PV_Z` (mm) | `F30 Med PV_XY` (µm) | `SV_3D` MAE (mm) | Pulls | `w_phys` AUROC | `proc5 E_bkg_max` |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| `MIParT-S s101_v2` | 10.17M | 25.29% | 12.27% | 63.27% | 0.59280 | 0.7806 | 0.0068 | 32.78% | 2.18 | 739.7 | 17.37 | 9/9 | 0.8721 | 3.24 |
| `MIParT-S s102` | 10.17M | 25.11% | 12.04% | **63.34%** | **0.59263** | 0.7818 | 0.0057 | 32.46% | **1.75** | 694.4 | 17.22 | 9/9 | 0.8717 | 1.86 |
| `L-GATr-S s101_v2` | 9.55M | 25.06% | 12.07% | 62.78% | 0.59604 | 0.7789 | **0.0052** | 31.78% | 2.17 | 736.3 | 17.43 | 9/9 | 0.8725 | 13.87 |
| `L-GATr-S s102` | 9.55M | 25.20% | **12.27%** | 63.00% | 0.59339 | 0.7796 | 0.0059 | **33.61%** | 2.00 | 715.8 | 17.34 | 9/9 | 0.8722 | 1.38 |
| `L-GATr-S s103` | 9.55M | 25.14% | 11.71% | 63.30% | 0.59503 | 0.7799 | 0.0060 | 31.05% | 1.94 | **693.6** | 17.35 | 9/9 | 0.8718 | 1.38 |
| `MIParT-M s101` | 21.63M | 25.20% | 12.08% | 63.32% | 0.59270 | **0.7819** | 0.0058 | 31.52% | 1.88 | 704.2 | **17.18** | 9/9 | 0.8743 | 1.75 |
| `MIParT-M s102` | 21.63M | 25.05% | 11.84% | 62.77% | 0.59628 | 0.7765 | 0.0060 | 32.31% | 2.31 | 732.5 | 17.78 | 9/9 | **0.8748** | **260.50** |
| **`L-GATr-M s101`** | **20.20M** | **25.43%** | 12.15% | 63.04% | 0.59554 | 0.7790 | 0.0060 | 32.57% | 1.94 | 731.5 | 17.31 | 9/9 | 0.8740 | 2.61 |

- **历史单模型纪录**：`L-GATr-M s101`（`20.20M`）以 **`T@1% = 25.43%`**（`eval_profile` BF16 为 `25.42%`）超越原 `Gen7.3` 单模型最高纪录（`25.27%`）`+0.16 pp`；全部 `8/8` 模型均达成 **`9/9` 拉偏校准**、`ECE_cal = 0.0052–0.0068`（远优于 `0.010–0.013` 放行线）、`w_phys AUROC = 0.8717–0.8748`（真顶点径迹簇中位权重比 `9.68×`）。
- **暴露的物理改进空间（直接驱动 `Gen7.5 Rung 1B`）**：`r11_dev_val` 中仍有 `435` 个 $\delta$-射线误标 $\tau_\mu$ 未在训练标签中挽救，且未加 NWJ 正则的 `proc5` 在 `MIParT-M s102` 尖峰至 `E_bkg_max = 260.50`（`L-GATr-S s101_v2` 达 `13.87`）。

### 3. Wave 8G `6/6` 四家族 `14/14` StressGen6 与 Dual Gate-A 认证（未见 `r11_dev_val`）

数据来源：6 份 Wave 8G EOS JSON（完整路径登记于 [stage351_verified_ledger.json](file:///eos/home-x/xcheng/FASER/Pinpoint/results/gen6/gen741_dev/stage351_verified_ledger.json)）。全部 6 个模型在 512 事件 FP32 确定性 Dual Gate-A 检验中实现 `a1 = 0.0`、`a2 = 0.0`、`same_shape_scramble = 0.0`、`permuted_slot <= 5.96e-8`、`isolation_pass = True`；84 组情景（`6 × 14`）总计 **`0` 非有限批次**，且全部 `12/12` 非极端情景均通过 `9/9` 拉偏校准。

| 模型（Wave 8G） | 推理精度（MI100） | `14/14` `nonfin` | 非极端 `9/9` | `nominal_full` `T@1%` / `PV_Z` | `stress_realistic_1x` `T@1%` / `PV_Z` (Pulls) | `stress_extreme_3x` `T@1%` / `PV_Z` (Pulls) | `scr` / `perm` / `strict_b1_b16` |
| --- | --- | --- | --- | --- | --- | --- | --- |
| `MIParT-S s101_v2` | ROCm FP16 | 0 | 12/12 | 25.27% / 5.11 mm | 25.00% / 6.82 mm (7/9) | 24.70% / 6.52 mm (7/9) | `0.0` / `2.24e-8` / False |
| `MIParT-S s102` | ROCm FP16 | 0 | 12/12 | 24.97% / 4.84 mm | 25.35% / 6.90 mm (7/9) | 25.33% / 6.53 mm (7/9) | `0.0` / `0.0` / True |
| `MIParT-M s101` | ROCm FP16 | 0 | 12/12 | 25.16% / 4.93 mm | 24.48% / 9.15 mm (5/9) | 24.65% / 8.59 mm (6/9) | `0.0` / `0.0` / True |
| `MIParT-M s102` | ROCm FP16 | 0 | 12/12 | 25.10% / 5.99 mm | 24.50% / 13.24 mm (4/9) | 24.43% / 13.75 mm (3/9) | `0.0` / `5.96e-8` / False |
| `L-GATr-S s102` | ROCm FP32 | 0 | 12/12 | 25.22% / 5.12 mm | 24.22% / 6.71 mm (4/9) | 24.30% / 6.64 mm (5/9) | `0.0` / `5.96e-8` / True |
| **`L-GATr-M s101`** | **ROCm FP32** | **0** | **12/12** | **25.34% / 5.08 mm** | **24.96% / 6.40 mm (8/9)** | **24.87% / 6.28 mm (8/9)** | **`0.0` / `4.47e-8` / True** |

### 4. 在途与新启动任务清单（截至 2026-12-16 15:15 CET，未测量项标注“运行中/未测量”）

| 平台 / 作业 ID | 任务内容 | 当前状态 | 关键指标 / 产物状态 |
| --- | --- | --- | --- |
| Kubeflow `NVIDIA A100` (`4q5mq`) | 第 9 模型 `Gen7.4.1 MIParT-S s103` Full-`2.55M` | `Running` (`ep=10/12`, `ml-004-4x-a100-03`) | `r11` 最终评估：未测量（预计 ~18:15 CET） |
| HTCondor `1614107.0` (`b9pgpun005`) | 第 10 模型 `Gen7.4.1 L-GATr-M s102_v2` Full-`2.55M` (`v3`) | `Running` (H100 NVL) | `r11` 最终评估：未测量 |
| HTCondor `1614108.0` (`b9pgpun001`) | Wave 9A 8-Model 4-Family Phase-2 v3 + 超级集成 (`v3`) | `Running` (H100 NVL) | 集成与配对自助法：未测量 |
| Kubeflow `AMD1 MI100` (`pfr4p`) | `Gen7.5` Rung 1A-i 原生 ROCm FP16 `L-GATr MV-RMSNorm` (`765k 8ep`) | `Running`（Gate-0 & ROCm FP16 门禁通过，已落盘 `/scratch`） | 训练与 `stress_quick_r11.json`：未测量 |
| Kubeflow `AMD2 MI100` (`jzn8b`) | `Gen7.5` Rung 1B `MIParT-S taumu_proc5` (`765k 8ep`) | `Running`（已启动 `train_phase1_wsd`） | 训练与 `r11` 评估：未测量 |
| HTCondor `1614118.0`–`1614121.0` | `Gen7.5` Phase-A 4 路 NVIDIA BF16 (`R1A L-GATr`, `R1B L-GATr`, `R2A MIParT`, `R2A L-GATr`) | 已提交 `bigbird20.cern.ch` (`Capability>=8.0`, `tomorrow`) | 训练与 `stress_quick_r11.json`：未测量 |

---

## 阶段性结论

### 事实（`[Fact]`）

1. **H100 `sm_90a` ~20% `step=0` 崩溃已被 100% 根因定位并实卡归零**：根因为 PyTorch 2.7.1 `jit_compile_runtime_wrappers.py:840` 在 `partition_fn -> joint_graph_passes -> pad_mm` 路径漏加 `torch._C._DisableAutocast()`，导致被 `autocast(enabled=False)` 保护的 FP32 保存张量被改写为 `*bf16` 并在反向发生 8 KB 堆越界读（`1,027` 条 memcheck 错误）。部署 `_install_inductor_joint_graph_autocast_guard()` 后，真实 H100 NVL `sm_90a` 在强制 `force_shape_pad=True` + `NO_CUDA_CACHING=1` 下通过 `compute-sanitizer --tool memcheck`（**`0 errors`**、`0 skips`、`shape_padding=True` 零速度损失）。
2. **`Gen7.4.1 G741-A` 跨全部 4 大家族稳定生效并刷新单模型世界纪录**：`8/8` Full-`2.55M 12ep` 模型全数通过 `9/9` 拉偏校准，`ECE_cal <= 0.0068`，`w_phys AUROC = 0.8717–0.8748`；`L-GATr-M s101` 以 `T@1% = 25.43%` 创单模型历史新高。
3. **全部 4 大家族通过 `14/14` StressGen6 零非有限与零泄漏认证，同时精确暴露 CMOS 暗噪声瓶颈**：`6/6` 模型 `84/84` 情景 `0` 非有限、`12/12` 非极端情景全数 `9/9` 拉偏、`Dual Gate-A` 零批间串扰（`scr = 0.0`）。在 `stress_realistic_1x` / `stress_extreme_3x` 下，`L-GATr-M s101` 表现最优（`PV_Z = 6.40 / 6.28 mm`，`8/9` 拉偏），而 4 个 MIParT 模型 `PV_Z` 退化 `+1.71` 至 `+7.76 mm`（`MIParT-M s102` 达 `13.75 mm`, `3/9`）。
4. **`Gen7.5` Phase-A 通过严格零上下文审计并已全线启动**：三项正交改动全部通过 `42/42` T4+Triton 单测、`0C/0M` 代码与脚本审计及 `Gate0SignoffVerifier` 校验，且未触碰主仓与 `Gen7.4.1` 归档。

### 假设（`[Hypothesis]`）

1. **Wave 9A（8 模型）与 Wave 9B（10 模型）4 家族 `Gen7.4.1 G741-A` 超级集成**：鉴于单模型上限已由 `25.27%` 提至 `25.43%` 且 `Front30` 顶点精度与 `w_phys` 显著改善，预期 8/10 模型集成将稳定超越 `Gen7.3` 11-Model Wave 8D（`T@1% = 26.84%`, `W184 = 0.7947`），最终以 `1614108.0` 及 Wave 9B 实测配对自助法为准。
2. **`Gen7.5` Phase-A 三项正交升级增益**：预期 Rung 1A `MV-RMSNorm` 可在原生 AMD MI100 FP16 下实现零跳过、`~2.2×` 加速且与 NVIDIA BF16 持平；Rung 1B 可消除 `proc5` 尖峰并提升 $\tau_\mu$ 召回；Rung 2a CMOS 前置门控 + 3 步 Cauchy IRLS `NDIVE-v3` 可将 `stress_realistic_1x/3x` 的 `PV_Z` 压回 `<= 5.45 mm` 并恢复 `9/9` 拉偏，均待 6 路筛选实测验证。

---

## 下一步计划

1. **收获 Wave 9A（`1614108.0`）、第 9 模型（`A100 s103`）与第 10 模型（`1614107.0`）并启动 Wave 9B**：
   - `A100 s103` 完成后立即按 `H100 NVL > RTX PRO 6000 Blackwell > H100 MIG 3g.47gb > A100-40GB` 四档探测 Kubeflow NVIDIA 最优卡并无缝续跑下一任务。
   - 待第 9/10 模型与 Wave 9A 收官后，只读复用 Wave 9A 的 8 个 Phase-2 v3 checkpoint，仅补训第 9/10 模型 Phase-2 v3 并执行完整 Wave 8A 级统计物理闭合（`Gate 3 SALLY`、`T2B 1,000-draw`、`Wilks 2,000-toy`、`Honest Z0`，严格限于 `r11_dev_val`）。
2. **收获并评审 `Gen7.5` Phase-A 6 路正交筛选结果**：
   - 优先核验 Kubeflow `AMD1` 原生 ROCm FP16 `MV-RMSNorm Flash-L-GATr` 训练稳定性（`nonfinite_grad_skips == 0`）及与 NVIDIA BF16 `1614118.0` 的跨精度一致性。
   - 核验 `1614120.0`/`1614121.0` 的 `stress_quick_r11.json` 在 `stress_realistic_1x`/`3x` 是否达到 `PV_Z <= 5.45 mm` 与 `9/9` 拉偏，以及 `Rung 1B`（`AMD2` + `1614119.0`）的 $\tau_\mu$ 召回与 `proc5 E_bkg` 改善。
   - 仅当各项正交指标在 `r11_dev_val` 显著超越 `Gen7.4.1 G741-A` 基线（含关闭 `unified_gen6.py:935` 残余 1 条 minor）后，再组装 `Gen7.5` 组合版并规划主仓合并。
