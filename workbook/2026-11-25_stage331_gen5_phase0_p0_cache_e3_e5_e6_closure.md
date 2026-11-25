# Stage 331 报告：Pinpoint-Gen5 Phase 0 基座、全量未封存 `r=0..15` RDataFrame CSR 缓存与 `E3 / E5 / E6` 因果统计闭合

**盲法与封存声明（`SealAuditGuard`）**：本阶段全流程在代码与数据层强制执行盲法零泄漏约束（`seal_violations = 0`）。对封存分割 `Cal-A (r = chunk_id % 20 in 16..17)`、`Cut-B (r in 18..19)`、`Confirm (shards/100..149)`、`sealed_truth_meta/` 以及废弃样本 `MC 10081-10084` / `v6_clean_v3`（含 `l2_ssl_300k`）执行 **0 次读取**，其所有指标均标注为 **`未测量`**。未封存保留集 `Dev-Holdout (r == 15)` 仅完成离线索引构建并施加只读保护（`chmod 444 / 0o444`），本阶段执行 **0 次模型评估**，所有评估指标均为 **`未测量`**；纯无监督池 `Pure-SSL (r == 14)` 物理剥离全部真值列（`truth_columns_count = 0`），有监督指标为 **`未测量`**。

**认识论标签规范**：全文所有核心论断显式标注 `[事实 / Observed fact]`、`[文献支持推论 / Literature-supported inference]`、`[假设 / Hypothesis]` 或 `[未知 / Unknown]`。

---

## 阶段目标

落地 Stage 330 蓝图中的 **Phase 0 不可绕过前置工程与因果/统计闭合门禁**，在进入 Phase 1（3D 击中级主干模型 `E1/E2`）之前，一次性消除 Stage 329 暴露的几何坐标错位、低纯度域路由、数据统计坍缩、尾部梯度坍缩与似然引擎失效问题：

1. **P0 物理与零泄漏治理基座**：实现 `src/analysis/flavour/gen5/` 下的 `SealAuditGuard`、`dbbdb51` 溯源门控坐标修复、纯观测前端（含 `pixelHits.edep` `MeV -> keV` 单位统一、1st-PE 指数时间漂移、`14,400 PE` SiPM 饱和与 Tobit 下限、3 通道 DAMPE 侧翼及 95/100 mm 磁铁孔径硬分离）以及训练专用半轻子 charm-$\nu$ 扣除真值运动学。
2. **全量未封存 `r in 0..15` 缓存构建**：通过 CERN HTCondor + ROOT RDataFrame（C++ 多线程）一次性扫描官方 `MC 10085-10088` 未封存 `4,063` 个 chunk（`4,061,785` 事例），生成 6 层 Parquet 索引与 4 个紧凑 CSR 缓存分片（EOS 总占用 $\le 10\,\text{GB}$，AFS 提交目录 $\le 1\,\text{MB}$）。
3. **`E5` 可观测域路由与门禁闭合（`E5-A..F`）**：用零泄漏纯观测 4 域路由器替代旧 `D1_obs`（`Front30` 纯度仅 `14.6%`），验收 `Front30_obs` 纯度 $\ge 88\%$、`Fortune` 泄漏 $< 8\%$、`PixDark 1e-5` 假触发率 $< 10^{-6}$、Gate-A 真值/单事例 i.i.d. 不变性、异方差 Student-$t$（$\nu=3$）残差 pull 及 4-域+CR 对 1-通道 $Z_0^{\text{sys}}$ 增益。
4. **`E3` 因果修复阶梯与健康闭合（`E3-A..G, E3-K`）**：在轻量 Phase 0 摘要代理网络 `Gen5P0MultimodalNet` 上完成 `N=64` 真实样本过拟合与分支级 EMA 梯度上限门禁（`E3-A`）、Gate-A 不变性（`E3-K`）及 `E3-B..G` 逐项因果修复消融。
5. **`E6` 统计发现引擎闭合（`E6-A..G`）**：完成多过程扩展非分箱/分箱 ATLAS-NSBI 轮廓似然引擎、有限 MC Barlow-Beeston-lite 与 5-seed 方差剖面、5 项 ATLAS 闭合检验、Hermans SBC、Tong Neyman-Pearson / Conformal RCPS 有限样本保真阈值与冻结潜空间 INFERNO 检验。

---

## 工作内容

1. **P0 物理几何、纯观测前端与 `E5-A..D` 路由审计（`det-phys`）**：
   - 在新分支 `feat/stage331-gen5-phase0-foundation`（基于 Stage 330 提交 `4611c67`）下实现 6 个核心模块：`src/analysis/flavour/gen5/{__init__.py, seal_and_splits.py, geometry_p0.py, observables_frontend.py, observable_router.py, truth_kinematics.py}` 及 3 套单元测试 `tests/test_gen5_{seal_and_splits.py, geometry_p0.py, truth_invariance.py}`（共 `20` 项测试全部通过）。
   - 开发与实测期间定位并修复 5 项隐藏缺陷：`pixelHits.edep` 在 ROOT 中物理单位为 `MeV` 而非 `keV`（实测 `p50 = 3.005e-3 MeV = 3.005 keV ≈ 1 MIP`）；`true_geometric_region_id` 中 Python 标量 `~True == -2` 改用 `np.logical_not(in_si)`；`_MC8588_CHUNK_RE` 仅匹配文件名以防路径斜杠误截 `chunk_id`；`4,096` 像素簇截断的前向优先加权由 `-50.0` 提升至 `-300.0` 以覆盖 150 mm 角落半径；`observable_router.py` Poisson 上界在 `1e-6` 处浮点相减 `-5.07e-17` 钳位至 `>= 0.0`。
   - 对未封存 `chunks 0..1`（`4,000` 事例）与全量 `Dev-Val (r==11)`（`252,667` 事例）执行 `E5-A..D` 实测并输出 `/eos/home-x/xcheng/FASER/Pinpoint/results/gen5/phase0/e5_observable_routing_audit.json`。

2. **HTCondor RDataFrame 全量缓存流水线（`cache-eng`）**：
   - 实现 `src/analysis/flavour/gen5/{fast_rdf_extractor.hpp, build_csr_cache_rdf.py}` 与 `tests/test_gen5_csr_cache.py`（`4/4` 通过），同步 C++ 与 Python 端的 `dbbdb51` 坐标修复、`-300.0` 8-连通像素聚类与 `Front30_obs` 路由器。
   - 检查 schedd 负载后选用最空闲兼容调度节点 `bigbird20.cern.ch`，通过 `~/condor/Pinpoint/stage331_gen5_cache/`（AFS 总计 `4.0 KB`）提交 Cluster `1587789`（`64` 作业 × `8` CPUs），处理全部 `4,063` 个未封存 ROOT chunk（`4,061,785` 事例，`0` 报错，清理全部 `_tmp_shards`），最终汇总至 `/eos/home-x/xcheng/FASER/Pinpoint/results/gen5/cache/`（`5.537 GB` / `du -sh = 5.2 GiB`）。

3. **ATLAS-NSBI 统计发现引擎与 `E6-A..G` 闭合（`stat-eng`）**：
   - 实现 `src/analysis/flavour/gen5/{nsbi_atlas.py, tail_conformal_np.py, eval_scorecard.py}` 与 `tests/test_gen5_nsbi_closure.py`（`9/9` 通过，含 Gate-A 真值与单事例 i.i.d. 合同测试）。
   - 修复 Stage 329 似然引擎 `Z0 = 0.0` 缺陷（移除错误先验截断与非驻点常数偏置，改用精确解析梯度 + 规范 5-过程密度比分解），执行 2,000 次零假设玩具、1,600 次备择假设玩具、500 抽样 Hermans SBC 与 1,000 次重尾 $\xi \in \{0.0, 0.1, 0.25\}$ 对比，结果写入 `/eos/home-x/xcheng/FASER/Pinpoint/results/gen5/phase0/e6_nsbi_closure_results.json`。

4. **`E3` 因果修复阶梯、健康门禁与 4 幅 300-DPI 英文图表（`code-diag`）**：
   - 实现 `src/analysis/flavour/gen5/{losses_and_health.py, tail_dro_inferno.py, run_phase0_e3_repair.py, plot_phase0_closure.py}` 与 `tests/test_gen5_overfit64_health.py`（`9/9` 通过）。
   - 在 GPU（`seed = 42`）运行 `E3-A`、`E3-K` 及 `E3-B..G / E5-E / E5-F` 全套消融，输出 `e3a_e3k_overfit64_health.json`、`e3_repair_and_e5ef_results.json` 及 4 幅 300-DPI 英文总结图（`/eos/home-x/xcheng/FASER/Pinpoint/results/gen5/phase0/figures/fig{1..4}_stage331_*.png`），均经独立审计目视检查无重叠或截断。

---

## 详细数据

### 1. P0 物理契约与 42 项单元测试汇总 `[事实 / Observed fact]`

#### 1.1 关键 P0 物理与数字化契约（`dbbdb51_mc8588`）

| 契约项 | Stage 329 旧实现 | Stage 331 Gen5 Phase 0 实现 | 验证依据 |
| :--- | :--- | :--- | :--- |
| `dbbdb51` 坐标修正 | `z_Si` 偏 `+10 mm`，`z_ScintV` 偏 `-16.01 mm`，`z_W_back` 偏 `-6.01 mm` | 溯源门控强制修正：`z_Si[0:12] -= 10.000 mm`（`z_Si[0]=-2991.995 mm`），`z_ScintV[0:30] += 16.010 mm`（`z_ScintV[0]=-2979.490 mm`），`z_W_back += 6.010 mm`；`54` 因果站 / `42` XY 双层 | `geometry_p0.py`, `test_gen5_geometry_p0.py` |
| 像素能量单位与转换标签 | 混用 MeV/keV 阈值 | 显式 `pixelHits.edep * 1000.0`（`MeV -> keV`），`3.08 keV/MIP`；`2x MIP` 转换对标签；`4,096` 前向优先（`-300.0`）8-连通聚类 | `observables_frontend.py`, `fast_rdf_extractor.hpp` |
| 闪烁体饱和、时间漂移与侧翼 | 无 Tobit 显式标定与 1st-PE 漂移修正 | `14,400 PE` 硬饱和截断 + Tobit 截尾下限 + 1st-PE 指数漂移 `2.1 / max(N_PE, 3)` ns + 3-通道 DAMPE 侧翼 | `observables_frontend.py`, `geometry_p0.py` |
| 下游 FASER 谱仪区域 | 混合磁铁孔径内外击中 | 硬分离孔径内 `r < 95 mm` 与孔径外 `r > 100 mm`（排除 `95-100 mm` 磁铁壁盲区），输出反号双缪子（OS dimuon）摘要 | `geometry_p0.py`, `observables_frontend.py` |
| 训练真值可见动量 | 含 charm 衰变逃逸中微子 | `true_p_vis` 扣除半轻子 charm 衰变逃逸 $\nu$（`Dev-Train` 中 `34,409` 例）；真值列与观测列物理隔离（`PURE_OBS_KEYS` vs `TRUTH_KEYS`） | `truth_kinematics.py`, `test_gen5_truth_invariance.py` |

#### 1.2 仓库新增模块与单元测试结果

全部 6 套单元测试位于 `tests/test_gen5_*.py`，覆盖 `15` 个 `src/analysis/flavour/gen5/` 模块（14 Python + 1 C++ header）：

| 测试文件 | 覆盖模块 | 测试数 | 结果 |
| :--- | :--- | :---: | :---: |
| [test_gen5_seal_and_splits.py](file:///eos/home-x/xcheng/FASER/Pinpoint/PinpointAnalysis/tests/test_gen5_seal_and_splits.py) | `seal_and_splits.py`（封存拦截、`r=15` 锁定、HT/Kish） | 8 | PASS |
| [test_gen5_geometry_p0.py](file:///eos/home-x/xcheng/FASER/Pinpoint/PinpointAnalysis/tests/test_gen5_geometry_p0.py) | `geometry_p0.py`（`dbbdb51` 坐标、54 站、95/100 mm、MCS、标量/向量区域） | 6 | PASS |
| [test_gen5_truth_invariance.py](file:///eos/home-x/xcheng/FASER/Pinpoint/PinpointAnalysis/tests/test_gen5_truth_invariance.py) | `observables_frontend.py`, `observable_router.py`, `truth_kinematics.py` | 6 | PASS |
| [test_gen5_csr_cache.py](file:///eos/home-x/xcheng/FASER/Pinpoint/PinpointAnalysis/tests/test_gen5_csr_cache.py) | `fast_rdf_extractor.hpp`, `build_csr_cache_rdf.py`（C++/Py 一致性、0-truth SSL） | 4 | PASS |
| [test_gen5_nsbi_closure.py](file:///eos/home-x/xcheng/FASER/Pinpoint/PinpointAnalysis/tests/test_gen5_nsbi_closure.py) | `nsbi_atlas.py`, `tail_conformal_np.py`, `eval_scorecard.py` | 9 | PASS |
| [test_gen5_overfit64_health.py](file:///eos/home-x/xcheng/FASER/Pinpoint/PinpointAnalysis/tests/test_gen5_overfit64_health.py) | `losses_and_health.py`, `tail_dro_inferno.py`, `run_phase0_e3_repair.py` | 9 | PASS |
| **合计** | **`src/analysis/flavour/gen5/`（15 文件）** | **42** | **42/42 PASS** |

---

### 2. 全量未封存 `r in 0..15` 六层数据索引与 CSR 缓存（`cache_manifest.json`） `[事实 / Observed fact]`

HTCondor 批处理：schedd `bigbird20.cern.ch`，Cluster `1587789`，`64/64` 作业成功（每作业 `8` CPUs），处理 `4,063/4,063` 未封存 ROOT chunk（`4,061,785` 事例），合并耗时 `2,437.7 s`，`seal_violations = 0`，EOS 缓存总大小 **`5.537 GB`**（`du -sh = 5.2 GiB`，远低于 `10 GB` 上限），AFS 提交目录仅 `4.0 KB`。

#### 2.1 六层 Parquet 索引表（总计 `411.4 MB`）

| 分层名称 | `r = chunk_id % 20` | 事例数 | 文件大小 (`MB`) | 列数 / 真值列 | `Front30_obs` 事例数 | Charm / 半轻子扣除 | 权限 / 状态 |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :--- |
| `Dev-Train` | `0..9` | `2,548,118` | `266.37` | `78` / 含训练真值 | `86,112` | `198,599` / `34,409` | 活跃训练池 |
| `Dev-Screen` | `10` | `253,000` | `26.61` | `78` / 含校准真值 | `8,539` | `19,520` / `3,486` | 超参/标定筛选 |
| `Dev-Val` | `11` | `252,667` | `26.60` | `79`（含 `2,304` `is_legacy_s329_val`） | `8,540` | `19,875` / `3,393` | 主验证集（`229,669` 本底） |
| `Legacy-Reg` | `12..13` | `504,000` | `53.02` | `80` / 含旧回归标记 | `16,907` | `39,480` / `6,919` | 历史回归对比 |
| `Pure-SSL` | `14` | `252,000` | `12.29` | **`39` / `0`（零真值列）** | `8,420` | `未测量`（剥离） | 仅纯观测 + 不透明 `ssl_event_uid` |
| `Dev-Holdout` | `15` | `252,000` | `26.49` | `78` / 锁定 | `8,555` | `19,578` / `3,445` | **`chmod 444 (0o444)`，零评估（未测量）** |
| `Cal-A / Cut-B / Confirm` | `16..19` / `shards 100..149` | **`未测量`** | **`未测量`** | **`未测量`** | **`未测量`** | **`未测量`** | **物理封存（0 次读取）** |

#### 2.2 四套紧凑 CSR 分片与 Horvitz-Thompson（HT）无偏性

| CSR 分片 | 路径（`/eos/.../gen5/cache/`） | 大小 | 事例数 | `Front30_obs` | 本底 / $\nu_\tau$ CC | HT 相对误差 / Kish $N_{\text{eff}}$ |
| :--- | :--- | :---: | :---: | :---: | :---: | :--- |
| `train80k_ht` | `train80k_ht_csr.npz` | `1,923.54 MB` | `80,000`（`20k`/类） | `36,312`（$\nu_\tau$ 全收 `6,312`） | `60,000` / `20,000` | 全局 HT 误差 **`1.83e-16`**（`<1e-4`），Kish $N_{\text{eff}} = 26,811.2$ |
| `dev_screen` | `dev_screen_csr.npz` | `1.542 GB` | `253,000`（全量无权） | `8,539` | `230,001` / `22,999` | 无加权，$N_{\text{eff}} = 253,000$ |
| `dev_val` | `dev_val_csr.npz` | `1.538 GB` | `252,667`（全量无权） | `8,540` | `229,669` / `22,998` | 无加权，$N_{\text{eff}} = 252,667$（`0.1% FPR ≈ 230` 无权本底） |
| `legacy_tune8k_p0` | `legacy_tune8k_p0_csr.npz` | `122.42 MB` | `8,000`（`2k` screen + `6k` val） | `237` | `6,000` / `2,000` | `Tune6k` 旧基准 P0 对照 |

**已识别跨分片 Schema 差异（Phase 1 P0 说明）** `[事实 / Observed fact]`：为控制全量 CSR 缓存严格处于 $\le 10\,\text{GB}$ EOS 预算内，`bar_flank_*_pe`（3 通道 DAMPE 侧翼阵列）已预存至 `train80k_ht_csr.npz` 与 `legacy_tune8k_p0_csr.npz`，但在 `dev_screen_csr.npz` 与 `dev_val_csr.npz` 中未冗余物化，可由已保存的 `bar_pe_sat` / `bar_station` / `bar_view_idx` 在线无损派生（或在 Phase 1 按需同步写入四分片）。

---

### 3. `E5` 可观测域路由、暗噪声压力、残差标定与多通道发现增益（`E5-A..F`） `[事实 / Observed fact]`

#### 3.1 `E5-A` vs `E5-B`：旧 `D1_obs` 与 Gen5 纯观测 4 域路由器对比

Gen5 路由器采用纯单事例观测门控（`SCINT_STATION_ACTIVE_PE=50`、`FRONT30_SCINT_MIN_PE=100`、`FRONT30_SCINT_X_MAX_MM=128`、`FRONT30_SI_Y_MARGIN_MM=6`、`cone=1.5 mm/blk`、`min_planes=2`、`min_pairs=5`、`min_unique_hits=5`、`min_edep_mip=0.45`）：

| 审计样本与路由器 | `Front30_obs` 纯度 | `Fortune` 泄漏 | `Interm150` 泄漏 | `OuterW` 泄漏 | `Front30` 效率 | 条件效率味偏 (`nue/nutau`) | `Front30_obs` 统计量（$\nu_\tau$ vs $W^{184}$ charm） | 门禁 |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :--- | :---: |
| 旧 `D1_obs`（`chunks 0..1`, `N=4,000`） | `14.64%` (`214/1,462`) | `46.10%` | `5.81%` | `33.45%` | `97.27%` | `1.105x`（全局率比） | 高度混杂 | FAIL |
| **Gen5 `Front30_obs`**（`chunks 0..1`, `N=4,000`） | **`100.00%`** (`146/146`) | **`0.000%`** | **`0.000%`** | **`0.000%`** | `66.36%` | `0.93x` | 无泄漏 | **PASS** |
| **Gen5 `Front30_obs`**（**全量 `Dev-Val r=11`, `N=252,667`**） | **`98.10%`** (`8,378/8,540`) | **`0.000%`** (`0/8,540`) | **`0.000%`** (`0/8,540`) | `1.90%` (`162/8,540`) | `54.92%` (`8,378/15,254`) | **`1.060x`** (`62.7%` vs `59.2%`) | **`639` $\nu_\tau$ CC vs `581` $W^{184}$ charm bg**（`Tune6k` 的 **`32.3x`**） | **PASS**（纯度 $\ge 88\%$，泄漏 $<8\%$） |

全量 `Dev-Val (r==11)` 四观测域分布：`Front30_obs = 8,540`、`Interm150_obs = 213`、`ScintOnly_obs = 191,192`、`InBore-Muon_obs = 52,722`（其中 `Interm150_obs` 仍较稀疏，含 `13` 例真 `Interm150_PPBlk`、`131` 例 `Fortune_ScintOnly` 及 `69` 例 `OuterW_NoSiXY` 反向散射事例，主要归因于中段无像素层且仅靠微弱前沿像素回溯触发）。

#### 3.2 `E5-C`（`PixDark` 暗噪声压力）与 `E5-D`（Gate-A 不变性）

- **`E5-C`（`100,000` 次蒙特卡洛试验）**：在 `ScintOnly` 事例满足前段闪烁体门控（概率 `22.85%`）条件下，注入像素暗计数率 `1e-6` 与 `1e-5`：标称暗噪声假触发 **`0 / 100,000`**；即使叠加 1% 硬尾（$\ge 0.45\,\text{MIP}$）最坏情景，假触发仍为 **`0 / 100,000`**，`1e-5` 下解析上界 **`5.65e-10 < 1e-6`**（**PASS**）。
- **`E5-D`（Gate-A 真值与单事例 i.i.d. 不变性）**：篡改全部真值列后观测域路由 `max_abs_diff = 0.0`；批内随机置乱 `perm_max_diff = 0.0`；子集切片 `subset_max_diff = 0.0`（**PASS**）。

#### 3.3 `E5-E`（异方差 Student-$t$ $\nu=3$ 残差 Pull 标定）与 `E5-F`（4-域+CR vs 1-通道 $Z_0^{\text{sys}}$）

在 `Dev-Screen (r==10)` 上按观测域拟合 Student-$t$（$\nu=3$，`STUDENT_T3_Q68 = 1.1969`）尺度乘子，在全量 `Dev-Val (r==11, N=252,667)` 上同时报告**可观测域视图**（无泄漏）与**真几何域视图**（仅诊断）：

| 评估视图（`Dev-Val r==11`） | 区域 | 事例数 $N$ | `p68_pull (x, y, z)` | `[0.85, 1.15]` 达标 | 中位 $\Delta_{XY}$ (`mm`) | 中位 $|\Delta_Z|$ (`mm`) | 中位预测尺度 `(x, y, z)` (`mm`) |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **可观测域（部署无泄漏）** | `Front30_obs` | `8,540` | **`[0.965, 0.967, 1.007]`** | **3/3** | **`0.731`**（$\le 0.75$） | `10.24` | `[0.70, 0.72, 10.47]` |
| **可观测域（部署无泄漏）** | `ScintOnly_obs` | `243,914`* | **`[0.995, 0.992, 0.998]`** | **3/3** | `9.00` | `30.64` | `[6.17, 5.60, 35.18]` |
| **可观测域（部署无泄漏）** | `Interm150_obs` | `213` | `[1.136, 1.446, 1.083]` | 2/3（Y 偏高） | `12.88` | `57.47` | `[11.30, 14.44, 80.56]`（稀疏波动） |
| **可观测域小计** | **3 域 × 3 轴** | `252,667` | — | **`8/9`**（未达 `9/9`） | — | — | `Interm150_obs` 待 Phase 1 改进 |
| 真几何域（仅离线诊断） | `Front30`（真） | `15,254` | `[0.644, 0.616, 0.797]` | 0/3 | `3.376` | `11.83` | `[1.99, 2.11, 12.82]`（双峰混合） |
| 真几何域（仅离线诊断） | `Interm150`（真） | `15,159` | `[1.043, 0.922, 1.110]` | 3/3 | `7.403` | `31.34` | `[6.17, 5.58, 35.33]` |
| 真几何域（仅离线诊断） | `ScintOnly`（真） | `222,254` | `[1.007, 1.014, 1.011]` | 3/3 | `9.052` | `31.10` | `[6.17, 5.60, 35.16]` |

*\*注：`student_t_pulls_obs_regime` 将 `ScintOnly_obs` 与 `InBore-Muon_obs` 合并为无前段硅径迹的量能器组；真几何 `Front30` 之所以出现 `0.616–0.797` 欠拉（`6/9`），是因为真 `Front30` 包含 `8,378` 例有像素径迹的 `Front30_obs`（尺度 `~0.7 mm`）与 `6,876` 例无有效像素径迹、落入 `ScintOnly_obs / InBore-Muon_obs`（尺度 `~6 mm`）的事例，构成物理双峰混合。*

- **`E5-F`（多通道发现显著度增益）**：
  - `Dev-Val (r==11)`：1-通道全局（12 bins）$Z_0^{\text{stat}} = 0.3956, Z_0^{\text{sys}} = 0.1850$ $\to$ **4-域 + 控制区（48 bins）** $Z_0^{\text{stat}} = 0.3972, Z_0^{\text{sys}} = \mathbf{0.1995}$（$\Delta Z_0^{\text{sys}} = +0.0145$，**4ch+CR > 1ch PASS**）。
  - `Legacy Tune6k P0`：1-通道全局（12 bins）$Z_0^{\text{sys}} = 0.1613$ $\to$ **4-域 + CR（36 bins）** $Z_0^{\text{sys}} = \mathbf{0.3101}$（$\Delta Z_0^{\text{sys}} = +0.1488$，**4ch+CR > 1ch PASS**）。

---

### 4. `E3` 因果修复阶梯与健康闭合（`E3-A..G, E3-K`） `[事实 / Observed fact]`

#### 4.1 重要方法说明与三套 Charm AUROC 严格区分

1. **轻量 Phase 0 代理网络定位**：`E3-B..G` 在紧凑 1D 摘要代理网络 `Gen5P0MultimodalNet` 上执行（尚不包含逐击中 3D 图网络/Transformer，后者属于 Phase 1 `E1/E2`）。因此其全局 `BA4 / Tau@1% / NLL`（`Dev-Val: 50.64% / 3.02% / 1.0966`）低于完整 3D 击中级 `Ref-L1-GN2+DRO`（`Tune6k: 55.13% / 6.40% / 1.0658`），这是结构表达能力而非修复失效所致；即便如此，该轻量代理在 `Front30_obs` 上已实现 `PV XY = 0.731 mm`（优于 `Ref-L1-GN2+DRO` 的 `1.27 mm` 且满足 $\le 0.75\,\text{mm}$ 门禁）。
2. **三套 Charm AUROC 指标严格区分（杜绝跨指标误比）**：
   - **指标 (1) `Tau_vs_W184_Charm_AUROC`**：在主判别量 $s_\tau$ 上区分 $\nu_\tau$ CC 与 $W^{184}$ charm 本底（核心物理目标；本阶段代理脚本未单独导出该列，列为 Phase 1 强制日志项）。
   - **指标 (2) `Charm_Head_AUROC`**：用专用辅助头 `charm_logit` 区分 charm 与轻味本底。`run_phase0_e3_repair.py:1728-1729` 输出的 `W184_Charm_AUROC = 0.6093 (Dev-Val) / 0.6161 (Tune6k P0)` 属于此指标，应与 Stage 329 的 `Gen4_SupOnly (0.6454)` / `SSL_Tail (0.6295)` 对照，**不得**与 `Ref-L1-GN2+DRO` 的 `0.5315` 直接横比。
   - **指标 (3) `Charm_vs_Light_Contam_on_s_tau`**：在 $s_\tau$ 上测得的 charm 相对轻味污染度（Stage 329 `Ref-L1-GN2+DRO = 0.5315` 属此定义）。

#### 4.2 `E3-A`（`N=64` 真实样本过拟合与梯度健康）与 `E3-K`（Gate-A）

| 门禁 | 配置与输入 | 实测值 | 验收阈值 | 结果 |
| :--- | :--- | :--- | :---: | :---: |
| **`E3-A`（130 步过拟合 + `PerBranchEMAGradCapper`）** | `train80k_ht_csr.npz` 真实 `N=64`（含 `40` 例 `Front30`），`seed=42`，峰值 VRAM `1,664.7 MB` | `Acc4: 26.56% -> 100.0%`；零偏置总损失 `2.2533 -> 0.0660`（主损失 `0.00012`）；`Front30 PV XY: 0.698 -> 0.154 mm`；各分支 `max_capped_ratio = 0.500`（`si: 0.500, cal: 0.500, spec: 0.0, fusion: 0.0`） | `Acc=100%`, `loss<0.15`, `PV<0.30 mm`, `ratio<=0.50` | **4/4 PASS** |
| **`E3-K`（Gate-A 真值与单事例 i.i.d. 不变性）** | 仅主干 & 含 `SpectralNormNPHead` 全模型 | 真值置乱 `max_abs_diff = 0.0`（主干与全模型）；i.i.d. 置乱 `perm = 0.0`、子集 `subset = 5.96e-8` | `truth == 0.0`, `iid <= 1e-6` | **4/4 PASS** |

#### 4.3 `E3-B..G` 因果修复消融表（`seed = 42`）

| 阶梯 / 变体 | 评估集 | `BA4 (%)` | `NLL` | `Tau AUROC` | `T@1% (%)` | `T@0.1% (%)` | `s_bg_std` | Top-1% FP `numu` (%) | `numu` 尾部反转 | `Charm_Head_AUROC`（指标 2） | `Front30_obs PV XY` (`mm`) | 单步门禁结论 |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :--- |
| `E3-B0`（保留 `2,560 NC+mu` 手术） | `Tune6k P0` | `51.78` | `1.0941` | `0.6629` | `2.00` | `0.27` | `0.715` | `33.3` | `False` | `0.6301` | `0.861` | 基线对照 |
| `E3-Clean`（去手术 + Menon 无偏） | `Tune6k P0` | `51.43` | `1.0944` | `0.6705` | **`3.14`** | **`0.40`** | `0.727` | `42.2`* | `False` | `0.6161` | `0.859` | `T@1%/0.1%` 上升；`E3-B` 中间 `numu_FP1` 门禁 `False`* |
| `E3-C0`（保留 `LORT + lmag`） | `Tune6k P0` | `51.41` | `1.0958` | `0.6702` | `3.60` | `0.20` | `0.692` | `44.4` | `False` | `0.4888` | `0.856` | `LORT+lmag` 压低 `s_bg_std` 与 `Charm_Head` (`0.489 -> 0.616`)；`E3-C` 预-DRO `T@1%` 门禁 `False` |
| `E3-D0`（`6*tanh` 内含 `-4.423` 先验偏置） | `Tune6k P0` | `52.13` | `1.0934` | `0.6716` | `2.47` | `0.13` | `0.332` | `31.1` | `False` | `0.5177` | — | 移除偏置后 `T@0.1% 0.13% -> 0.40%`，`alive_grad = 1.000` (**E3-D PASS**) |
| `E3-E0`（解冻 Top-65% 主干精调尾部） | `Tune6k P0` | `48.23` | `1.1377` | `0.5667` | **`0.73`** | **`0.00`** | **`0.067`** | **`88.6`** | **`True`** | `0.4840` | — | **复现 Stage 329 崩塌！** |
| `E3-F0`（冻结主干 + TPAUC） | `Tune6k P0` | `51.43` | `1.0944` | `0.6212` | `1.27` | `0.13` | `0.162` | `46.7` | `False` | `0.5177` | — | 仅冻结+TPAUC 尾部弱 |
| **`E3-G`（冻结主干 + `SpectralNormNPHead L<=2` + 双带 `[0.1%,1%]` RU-KL-DRO + INFERNO）** | **`Tune6k P0`** | **`51.43`** | **`1.0944`** | **`0.6717`** | **`3.27`** | **`0.20`** | **`0.802`** | **`22.2`** | **`False`** | **`0.6161`** | **`0.859`** | **`E3-E PASS`（`lip=0.564<=2`），`E3-F PASS`（`+2.00 pp` over TPAUC）** |
| **`E3-G` 全套（主验证集）** | **`Dev-Val r=11` (`N=252,667`)** | **`50.64`** | **`1.0966`** | **`0.6699`** | **`3.02`** | **`0.39`** | **`0.815`** | **`59.2`**（自然流强 $\nu_\mu$ 占比 `58%`） | **`False`** | **`0.6093`** | **`0.731`**（`<= 0.75`） | `Front30_obs PV XY` 达标；3D 主干留待 Phase 1 |

*\*注：`E3-Clean` 尚未叠加冻结 `SpectralNormNPHead + RU-KL-DRO`，其 `Tune6k` Top-1% FP `numu` 为 `42.2%`；叠加冻结 DRO 后在 `E3-G` 立即压降至 **`22.2%`**。`Dev-Val` 为自然物理流强分布（$\nu_\mu$ CC 占全部事例 `58%`），故 Top-1% FP 中 `numu` 占 `59.2%` 属于无反转的自然比例。*

---

### 5. `E6` ATLAS-NSBI 统计发现引擎闭合（`E6-A..G`） `[事实 / Observed fact]`

所有 7 项统计引擎闭合检验（`e6_nsbi_closure_results.json`，耗时 `607.6 s`，`seal_violations = 0`）均达成或按设计暴露真实未标定偏差：

| 检验编号 | 检验内容与样本 | 关键实测数值 | 验收标准 | 结论 |
| :--- | :--- | :--- | :---: | :---: |
| **`E6-A`** | Asimov 驻点与 Stage 329 `Z0=0` 修复 | 解析 5-过程：$\|\nabla\|_\infty = 6.39\times 10^{-14}$，$\hat\mu = 1.0000$，$Z_0 = 5.403$；实测 Stage 329 `Tune6k`：`Ref_L1` $\|\nabla\|_\infty = 1.78\times 10^{-13}$ / $Z_0^{\text{sys}} = 0.6457$，`SSL_Tail` $7.74\times 10^{-13}$ / $0.5748$，`Full_Blend` $5.33\times 10^{-13}$ / $0.3057$ | $\|\nabla\|_\infty < 10^{-9}$，$Z_0^{\text{sys}} > 0$ | **PASS**（彻底消除 `Z0=0` 漏洞） |
| **`E6-B`** | `2,000` 零假设玩具 + `4×400` 备择玩具 | 零假设：`zero_frac = 0.519`（理论 `0.50`），正支 vs $\chi^2_1$ **`KS p = 0.8575`**，$P(Z>1/2/3) = 0.1525 / 0.0215 / 0.0010$（渐近 `0.1587 / 0.0228 / 0.00135`）；备择（$\mu \in \{1,2\}, \theta_{\text{charm}} \in \{0, \pm 1\}$）：`pull_mean in [-0.093, -0.016]`，`pull_std in [0.952, 1.015]` | `KS p > 0.05`，`pull_std ≈ 1` | **PASS** |
| **`E6-C`** | 有限 MC（BB-lite）+ 5-seed 方差剖面（`400` 试/点） | 未剖面 95% 覆盖崩塌至 `16.5% / 13.25% / 18.25%`（$N_{\text{MC}} \in \{5\text{k}, 50\text{k}, 230\text{k}\}$）；启用 BB-lite + 5-seed 剖面后恢复至 **`95.50% / 94.50% / 95.50%`**（68% 覆盖 `66.25% / 70.75% / 66.00%`） | 95% 覆盖恢复至标称带 | **PASS** |
| **`E6-D`** | ATLAS 5 项闭合门禁（解析 5-过程 vs Stage 329 融合分数） | **解析 5-过程 5/5 PASS**：Gate1 CARL 斜率 `0.968–1.021`（误差 `0.032`）；Gate2 重加权 `mean chi2/ndof = 1.142 < 1.30`；Gate3 `±1σ` morphing `1.086 < 1.30`；Gate4 5-seed `CV = 0.34% < 5%`；Gate5 非分箱/分箱 `3.02x`。**Stage 329 融合分数（经 2k Screen 线性 CARL 校准后仍失败）**：Gate1 斜率误差 `0.321`（FAIL）、Gate2 `chi2/ndof = 14.79`（FAIL）、Gate5 `5.61x` | 解析 5/5 闭合；真实密度比失配被灵敏检出 | **PASS**（证明旧分数仅靠事后线性 CARL 无法闭合） |
| **`E6-E`** | `500`-draw Hermans SBC | 全分位点（`10%..95%`）`max_abs_coverage_error = 2.20%`（`cov@68% = 67.2%`, `cov@95% = 96.0%`） | 最大误差 `< 3.0%` | **PASS** |
| **`E6-F`** | `1,000` 次重尾阈值对决（$\alpha = 10^{-3}, \delta = 0.05$） | $\xi = 0.25$（$N_{\text{cal}} = 4.5\text{k} / 50\text{k} / 230\text{k}$）：旧 `POT-GPD(xi_prior=0.05)` 违约率 **`98.1% / 99.7% / 100.0%`**（`4.5k` 处 `p95 = 2.33x alpha`）；**Tong NP & Conformal RCPS** 违约率 **`0.5% / 3.5% / 5.0%`**（`230k` 处均值 `0.89x alpha`）；$\xi = 0.0$ 时违约率 `1.7% / 3.4% / 3.2%` | 违约率 $\lesssim \delta = 5\%$，淘汰无保障 GPD 外推 | **PASS** |
| **`E6-G`** | 冻结潜空间 `INFERNO` vs 固定分箱 CE | 施加 `30%` charm + `5%` 能量标度系统误差：CE $Z_0$ 由 `7.712` 跌至 `5.654`（`-26.7%`）；`INFERNO` 由 `8.054` 仅降至 **`7.869`**（`-2.3%`），相对 $Z_0^{\text{sys}}$ 增益 **`+39.18%`** | 增益 $\ge +8\%$ | **PASS** |

---

### 6. 图表、产物路径与复现命令 `[事实 / Observed fact]`

#### 6.1 4 幅 300-DPI 英文总结图（`/eos/home-x/xcheng/FASER/Pinpoint/results/gen5/phase0/figures/`）

1. [fig1_stage331_p0_cache_and_e5_routing.png](file:///eos/home-x/xcheng/FASER/Pinpoint/results/gen5/phase0/figures/fig1_stage331_p0_cache_and_e5_routing.png)：全量 `4.06M` 事例六层缓存结构、旧 `D1_obs` vs Gen5 `Front30_obs` 混淆纯度与 `PixDark 1e-5` 零假触发压力结果。
2. [fig2_stage331_e3_overfit64_and_grad_repair.png](file:///eos/home-x/xcheng/FASER/Pinpoint/results/gen5/phase0/figures/fig2_stage331_e3_overfit64_and_grad_repair.png)：`E3-A` 130 步真实 `N=64` 过拟合曲线（`Acc -> 100%`、`loss -> 0.066`、`PV XY -> 0.154 mm`）与分支级 EMA 梯度上限监控。
3. [fig3_stage331_e3_tail_and_pv_closure.png](file:///eos/home-x/xcheng/FASER/Pinpoint/results/gen5/phase0/figures/fig3_stage331_e3_tail_and_pv_closure.png)：`E3-B..G` 尾部修复阶梯（含解冻 `E3-E0` 崩塌复现）、`E5-E` 可观测域 Student-$t$ 残差 pull 与 `E5-F` 4-域+CR 发现增益。
4. [fig4_stage331_e6_atlas_nsbi_and_tong_np.png](file:///eos/home-x/xcheng/FASER/Pinpoint/results/gen5/phase0/figures/fig4_stage331_e6_atlas_nsbi_and_tong_np.png)：`E6-B` 2,000 零假设玩具分布、`E6-C` 有限 MC 覆盖恢复、`E6-E` Hermans SBC、`E6-F` 重尾 `POT-GPD` vs Tong NP/RCPS 违约对比与 `E6-G` INFERNO 系统误差鲁棒性。

#### 6.2 核心 JSON 与数据产物路径

- 缓存清单：[cache_manifest.json](file:///eos/home-x/xcheng/FASER/Pinpoint/results/gen5/cache/cache_manifest.json)
- `E5-A..D` 审计：[e5_observable_routing_audit.json](file:///eos/home-x/xcheng/FASER/Pinpoint/results/gen5/phase0/e5_observable_routing_audit.json)
- `E6-A..G` 统计闭合：[e6_nsbi_closure_results.json](file:///eos/home-x/xcheng/FASER/Pinpoint/results/gen5/phase0/e6_nsbi_closure_results.json)
- `E3-A / E3-K` 健康门禁：[e3a_e3k_overfit64_health.json](file:///eos/home-x/xcheng/FASER/Pinpoint/results/gen5/phase0/e3a_e3k_overfit64_health.json)
- `E3-B..G / E5-E / E5-F` 消融结果：[e3_repair_and_e5ef_results.json](file:///eos/home-x/xcheng/FASER/Pinpoint/results/gen5/phase0/e3_repair_and_e5ef_results.json)
- HTCondor 提交目录：`~/condor/Pinpoint/stage331_gen5_cache/`（`4.0 KB`）

#### 6.3 验证与复现命令

```bash
source /cvmfs/sft.cern.ch/lcg/views/LCG_108_cuda/x86_64-el9-gcc13-opt/setup.sh

# 1. 全量 42 项 Gen5 单元测试
PYTHONPATH=src python3 -u -m unittest discover -s tests -p "test_gen5_*.py" -v

# 2. E5-A..D 可观测域路由与 PixDark 压力审计
PYTHONPATH=src python3 -m analysis.flavour.gen5.observable_router \
  --dev-val-index /eos/home-x/xcheng/FASER/Pinpoint/results/gen5/cache/dev_val_index.parquet \
  --output-json /eos/home-x/xcheng/FASER/Pinpoint/results/gen5/phase0/e5_observable_routing_audit.json

# 3. E6-A..G 统计发现引擎闭合验证
PYTHONPATH=src python3 tests/test_gen5_nsbi_closure.py \
  --run-full-e6 \
  --output /eos/home-x/xcheng/FASER/Pinpoint/results/gen5/phase0/e6_nsbi_closure_results.json

# 4. E3-A..G / E3-K / E5-E..F 因果修复阶梯与 4 幅 300-DPI 英文图生成
PYTHONPATH=src python3 -m analysis.flavour.gen5.run_phase0_e3_repair \
  --mode all --steps-e3a 130 --seed 42
PYTHONPATH=src python3 -m analysis.flavour.gen5.plot_phase0_closure
```

---

## 阶段性结论

### 已有数据证据支持的事实结论 `[事实 / Observed fact]`

1. **P0 几何/单位契约与全量清洁缓存已闭环落地**：`dbbdb51` 坐标修复、`pixelHits.edep` `MeV -> keV` 统一、硬 95/100 mm 谱仪分离与 `4,061,785` 事例六层缓存（`5.2 GiB` EOS、`0` 封存违规、`0` 真值 `Pure-SSL`、`chmod 444` 锁定 `Dev-Holdout`、HT 误差 `1.83e-16`）全部经 `42/42` 单元测试与集群产物核验。`Dev-Val (r==11)` 提供 `229,669` 无权本底与 `581` 例 `Front30_obs` $W^{184}$ charm 本底（为旧 `Tune6k` 的 `32.3x`），彻底解除低统计量瓶颈。
2. **`E5` 纯观测路由消除域混杂与暗噪声风险**：Gen5 `Front30_obs` 在全量 `252,667` `Dev-Val` 事例上达到 `98.10%` 纯度与 `0.000%` `Fortune / Interm150` 泄漏（旧 `D1_obs` 仅 `14.64%` 纯度、`46.10%` `Fortune` 泄漏），`PixDark 1e-5` 假触发解析上界 `5.65e-10 < 1e-6`，Gate-A 真值与单事例 i.i.d. 严格零偏差；4-域 + CR 轮廓似然在 `Dev-Val` 与 `Tune6k P0` 上均稳定优于 1-通道全局模型。
3. **`E3` 因果链被精确复现并由冻结谱范数 DRO 闭环修复**：`E3-A` 证实加装分支级 EMA 梯度上限后真实 `N=64` 样本可直接拟合至 `Acc=100.0%`、零偏置损失 `0.0660`、`Front30 PV XY = 0.154 mm`；`E3-E0` 精确复现了 Stage 329 解冻主干导致的尾部坍缩（`T@1% -> 0.73%`、`T@0.1% -> 0.00%`、`numu_FP1 -> 88.6%`），而冻结主干 + `SpectralNormNPHead (L <= 2)` + 双带 `[0.1%, 1%]` RU-KL-DRO + INFERNO 稳定恢复尾部性能并将 `Tune6k` `numu_FP1` 压至 `22.2%`，同时在 `Dev-Val` 上取得 `Front30_obs PV XY = 0.731 mm`（达标 $\le 0.75\,\text{mm}$）与 `8/9` 可观测域 Student-$t$ 残差 pull 闭合。
4. **`E6` 统计引擎 7/7 闭合且证伪旧 `POT-GPD` 外推**：Asimov 驻点误差 $\le 7.74\times 10^{-13}$ 彻底修复 `Z0 = 0`；2,000 零假设玩具符合 $\frac{1}{2}\delta_0 + \frac{1}{2}\chi^2_1$（`KS p = 0.8575`）；BB-lite + 5-seed 剖面将有限 MC 95% 覆盖从 `13.25%–18.25%` 恢复至 `94.5%–95.5%`；在 $\xi = 0.25$ 重尾场景下，旧 `POT-GPD` 违约 `98.1%–100.0%`，而 Tong NP 与 Conformal RCPS 严格守住 $\le 5.0\%$ 有限样本保真上界；冻结潜空间 INFERNO 在 `30%` charm + `5%` E-scale 系统误差下实现 `+39.18%` $Z_0^{\text{sys}}$ 相对增益。

### 明确遗留缺口与待验证假设

1. **`Gen5P0MultimodalNet` 为轻量 1D 代理而非最终 3D 击中主干** `[事实 / Observed fact]`：其 `BA4 = 50.64%`、`Tau@1% = 3.02%` 受限于未接入逐击中 3D 硅径迹/量能器图结构；预期 Phase 1 引入物理等变 3D 击中主干后将系统性超越 `Ref-L1-GN2+DRO`（`55.13% / 6.40%`）`[假设 / Hypothesis]`。
2. **三项 Phase 0 暴露的精确技术待办** `[事实 / Observed fact]`：
   - 跨分片 schema 差异：为满足 $\le 10\,\text{GB}$ EOS 预算，`dev_screen_csr.npz` 与 `dev_val_csr.npz` 未冗余物化 `bar_flank_*_pe`（`train80k_ht_csr.npz` 已有），需在 Phase 1 `E1-D` 数据加载器中由 `bar_pe_sat / bar_station / bar_view_idx` 在线派生或同步写入四分片。
   - `Interm150_obs` 稀疏域（`Dev-Val N=213`，`Y-pull = 1.446` 导致可观测域 pull 为 `8/9` 而非 `9/9`），需在 Phase 1 决定是改进中段触发判据还是与无硅量能器通道合并建模。
   - `E6-D` 在 Stage 329 融合分数上即便经 2k Screen 线性 CARL 校准后仍出现 `Gate1/Gate2` 失败（证明需要原生多过程良好校准的 Gen5 分数）；同时 `eval_scorecard.py` 已完整实现三套 Charm AUROC 计算，须在 Phase 1 训练评估循环（取代 `run_phase0_e3_repair.py` 简化日志）中统一接入 `eval_scorecard.evaluate_universal_scorecard()` 独立列报。

---

## 下一步计划（Phase 1 入口任务）

1. **统一 CSR 侧翼读取与接入 `eval_scorecard.evaluate_universal_scorecard()`（前置 P0 衔接）**：
   - 所需输入：`dev_screen_csr.npz` / `dev_val_csr.npz`（在线派生或同步 `bar_flank_*_pe`）与已实现的 `eval_scorecard.py`。
   - 验收标准：全部 4 个 CSR 分片在 `E1-D` 数据管道中提供一致的 3 通道 DAMPE 侧翼特征；Phase 1 评估脚本全面调用 `eval_scorecard.evaluate_universal_scorecard()`，同步输出 `Tau_vs_W184_Charm_AUROC`（指标 1）、`Charm_Head_AUROC`（指标 2）与 `Charm_vs_Light_Contam_on_s_tau`（指标 3）。
2. **启动 Phase 1 物理等变 3D 击中级特征与架构验证（`E1` / `E2` 消融）**：
   - 所需输入：`train80k_ht_csr.npz`、`dev_screen_csr.npz`、`dev_val_csr.npz`（全程零触碰 `Dev-Holdout r==15` 与封存分割 `r >= 16`）。
   - 验收标准：在 `Dev-Val (r==11)` 上首先通过 `E3-A`（`N=64` 过拟合）与 `E3-K`（Gate-A）门禁，再在 `E1-A..E` 特征消融（含 `2x MIP` 转换对标签、1st-PE 时间、Tobit 饱和、DAMPE 侧翼、95/100 mm 谱仪）和 3D 击中级主干上稳定超越 `Ref-L1-GN2+DRO`（目标：`BA4 >= 58%`、`Tau@1% FPR >= 10%`、`Tau@0.1% FPR >= 2%`、`Front30_obs PV XY <= 0.70 mm`、可观测域 Student-$t$ pull `9/9`、ATLAS 5-gate 全部闭合）。
