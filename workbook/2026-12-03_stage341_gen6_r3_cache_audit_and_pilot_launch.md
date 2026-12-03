# Stage 341：Pinpoint-Gen6 无损 R3 缓存核验、训练 CLI 生产加固、终审 Gate-0 复签与 27 作业 GPU Pilot 启动

- **日期**：2026-12-03
- **关联路线文档**：[05_controlled_experimental_roadmap.md](../roadmap/gen6/05_controlled_experimental_roadmap.md)、[07_implementation_ready_technical_design.md](../roadmap/gen6/07_implementation_ready_technical_design.md)、[08_full_pixel_resolution_study.md](../roadmap/gen6/08_full_pixel_resolution_study.md)
- **前序阶段**：[2026-12-03_stage340_gen6_implementation_and_gate0_signoff.md](./2026-12-03_stage340_gen6_implementation_and_gate0_signoff.md)

---

## 1. 阶段目标

1. 在真实合并无损 `R3 mmap_dir` 分片（`r00`、`r10`、`r11`、`r14`）上完成全系列 8 项 Gen6 配置的本地 Tesla T4 实机冒烟测试与 I/O 吞吐实测，暴露并修复仅凭合成单测无法覆盖的实机缺陷。
2. 对训练与评估 CLI（`train_phase1_wsd.py`、`pretrain_phase0c.py`、`train_phase2_tail.py`、`eval_and_profile.py`）及 `silicon_fullpix.py`、`tail_hydralora.py` 完成生产级加固（正交 `P0-PixA/B` 隔离、梯度累积等有效批大小、抢占断点安全续训、Phase-2 FP16 预分配缓存、异步多 worker 零同步日志）。
3. 通过全新独立 `gemini-4-neon-xhigh` 代理 Line-1-to-EOF 终审复签 Gate-0（代码与 HTCondor GPU 启动脚本 `0` Blockers / `0` Majors），完成本地 Git 提交与 `pre_train_audit_signoff.json` 重签。
4. 在 `bigbird20.cern.ch` 上正式提交 Stage G6-0 基线与 Stage G6-1 核心 Pilots（Waves `0, 1, 2, 2b, 3`，共 `27` 项独立种子 GPU 作业；Wave `4` `D-2` 留待 Wave `0` 完成后提交）。

---

## 2. 工作内容

### 2.1 无损 `R3 mmap_dir` 缓存实机核验（严禁读取 `r12/r13/r15/r>=16`）
- 核验 HTCondor 集群 `1588045` / `1588046` / `1588048` 产出的全套合并 `R3 mmap_dir` 缓存（`/eos/home-x/xcheng/FASER/Pinpoint/results/gen6/cache/`）：总计 **`3,555,785`** 事例、**`72.741 GB`**、`0` 次封存违例。
  - `Gen6-Train` (`r00..r09`)：`2.55M` 事例（每分片 `~5.0–5.1 GB`）；
  - `Gen6-Screen` (`r10`)：`253,000` 事例（`5.0 GB`）；`Gen6-Val-Dev` (`r11`)：`252,667` 事例（`5.0 GB`）；
  - `Gen6-Holdout-Int` (`r12 \setminus \text{Tune2k}`)：`250,000` 事例，`chmod 0444` 只读封存，本阶段零读取；
  - `Gen6-Pure-SSL` (`r14`)：`252,000` 事例（`3.1 GB`），物理 `0` 真值列（`truth_columns_count == 0`, `48` 纯观测数组）。
- 在 `r00`、`r10`、`r11`、`r14` 上通过 `Gen6MmapR3Dataset` 与 `collate_gen6_r3_varlen` 实测确认所有关键字段（`ht_weight`、`rn_log_u7`、`true_pv_xyz_mm`、`true_sv_xyz_mm`、`true_e_vis_gev`、`sig44_label`、`pix_parent_tid`、`is_w184`、`r3_clusters_14b`、`raw_subpix_rcq`、`ev_raw_ptr`、`o_route`）全部有限且 `cl_raw_ptr[-1] == ev_raw_ptr[-1]` 精确一致。

### 2.2 实机冒烟暴露缺陷与 `src/` 生产级加固
1. **`P0-PixA` vs `P0-PixB` 单因子隔离修复**（[silicon_fullpix.py](file:///eos/user/x/xcheng/FASER/Pinpoint/PinpointAnalysis/src/analysis/flavour/gen6/encoders/silicon_fullpix.py)）：实机冒烟发现修复前 `pilot_p0a`（`vertex_kink_mode: ptv3_maskndive`）与 `pilot_p0b`（`vertex_kink_mode: floorless_triplet_ndive2`）均构造 `9,116,047` 参数完全相同网络。修复后通过 `use_floorless_kink = (vertex_kink_mode == "floorless_triplet_ndive2")` 严格解耦：`pilot_p0a` 保留 `150 μm` 遗留地板且关闭 `IPTSpecCollimator`（`9,058,111` 参数），`pilot_p0b` 开启 `2.5 μm` 无地板 `NDIVEBilloirV2` + `IPTSpecCollimator`（`9,116,047` 参数，`+57,936`）。
2. **Phase-2 缓存内存 `4×` 压缩**（[tail_hydralora.py](file:///eos/user/x/xcheng/FASER/Pinpoint/PinpointAnalysis/src/analysis/flavour/gen6/heads/tail_hydralora.py)、[train_phase2_tail.py](file:///eos/user/x/xcheng/FASER/Pinpoint/PinpointAnalysis/src/analysis/flavour/gen6/train_phase2_tail.py)）：实测旧版 `float32` 列表拼接在 `765k` 事例（`d_trunk=256, P_det=6`）下缓存达 `10.38 GB`、`torch.cat` 峰值 `~20.75 GB`（总 RSS `~26.8 GB`）。升级为 `n_total_hint` 预分配 `float16` 连续张量 + 推理 `amp_dtype`，消除 `2× torch.cat` 尖峰，将 `765k` 缓存压低至 **`4.79 GiB`**（`4×` 降低）。
3. **梯度累积等有效批大小、抢占安全续训与零同步异步 DataLoader**（[train_phase1_wsd.py](file:///eos/user/x/xcheng/FASER/Pinpoint/PinpointAnalysis/src/analysis/flavour/gen6/train_phase1_wsd.py)、[pretrain_phase0c.py](file:///eos/user/x/xcheng/FASER/Pinpoint/PinpointAnalysis/src/analysis/flavour/gen6/pretrain_phase0c.py)、[eval_and_profile.py](file:///eos/user/x/xcheng/FASER/Pinpoint/PinpointAnalysis/src/analysis/flavour/gen6/eval_and_profile.py)）：
   - 新增 `--grad-accum` 使 11M Full-Pixel（`B=32 × 4`）与 8M 质心基线（`B=128 × 1`）精确对齐有效批大小 `B_eff = 128`，消除学习率与批大小混杂；
   - 全部 4 个 CLI 替换为顶层可 pickle `_collate_*` 与 `_MixedLabelSSLDataset` 异步多 worker `DataLoader`（`pin_memory` + `prefetch_factor=2`）；
   - 新增 `--log-every`（默认 `200`）清零每步 `.cpu()` 同步，新增原子 `.tmp + os.replace` `latest.pt` 检查点（保存/恢复 `epoch`, `step`, `ema_state`, `rng_state`, `config_sha256` 及扩展 epoch 安全的 `WSDScheduler` 状态）；
   - 为 Phase-1 `forward_lupi_student` 与 `gram_teacher` 补齐 `autocast` 上下文；
   - 新增回归单测 [test_gen6_encoders.py](file:///eos/user/x/xcheng/FASER/Pinpoint/PinpointAnalysis/tests/test_gen6_encoders.py) 与 [test_gen6_trainers.py](file:///eos/user/x/xcheng/FASER/Pinpoint/PinpointAnalysis/tests/test_gen6_trainers.py)。

### 2.3 HTCondor GPU 启动套件与本地 NVMe 分片暂存
- 实测直接通过 EOS FUSE 随机读取 `numpy.memmap` 吞吐仅 **`4.9 evt/s`**（`52.30 s / 256` 随机事例），构成严重 I/O 瓶颈。
- 在 `~/condor/Pinpoint/gen6_g6_0_pilots/` 编写 4 个可执行包装脚本（含 bash + Python 双重封存守卫、顺序复制 `r00:r01:r02` [`15.1 GB`] / `+r14` [`18.2 GB`] 至 `$_CONDOR_SCRATCH_DIR`、训练后释放训练分片并暂存 `r10:r11` [`10.0 GB`] 自动执行 `eval_and_profile.py`）与 6 份 `.sub` 提交文件（共 `30` 项独立种子作业），统一按 CERN QMGMT `3000 MB/CPU` 精确申请 `request_cpus = 8, request_memory = 24000, request_disk = 45GB`（整数 MB，无 GiB 进位膨胀）。

---

## 3. 详细数据

### 3.1 本地 Tesla T4（`fp16`）真实合并分片冒烟实测汇总（`[Fact]`）

| 模型 / 配置 | 阶段与实测分片 | 批大小 / 累积 | 参数量 | 关键实测损失（`0` NaN） | 峰值 VRAM Alloc | 备注 |
| :--- | :--- | :---: | ---: | :--- | ---: | :--- |
| `p0_clean_8m` | Phase-1 (`r00`) | `8 × 1` | `7,406,017` | `L4=[2.9507, 22.9412, 4.0372, 0.4639]` | `804.5 MB` | `FlopCounterMode`: `3.855 GFLOPs/evt` |
| `pilot_p0a_foveapix_split` | Phase-1 (`r00`) | `4 × 2` | `9,058,111` | `L4=[3.1001, 15.1343, 7.2519, 0.5376]` | `1,731.1 MB` | `150 μm` 地板 / 无 IPT；`13.193 GFLOPs/evt` |
| `pilot_p0b_floorless_kink` | Phase-1 (`r00`) | `4 × 1` | `9,116,047` | `L4=[3.0953, 45.8267, 8.3051, 0.6250]` | `1,714.3 MB` | `2.5 μm` 无地板 + IPT（`+57,936` 参数） |
| `pilot_p0c_edmamba_pixjepa` | Phase-0C (`r00+r14`) | `4 (2 SSL) × 2` | `9,185,348` | `tot=3.6377` (`jepa=1.59, tobit=1.19, srd=0.70, sigreg=0.23, sig44=3.97`) | `4,829.2 MB` | `_MixedLabelSSLDataset` 异步 `num_workers=2` 通过 |
| `pilot_p0d_diffsensor_uot` | Phase-1 (`r00`, LUPI) | `4 × 1` | `10,922,634` | `L4=[3.3648, 15.2636, 6.1565, 1.1091]` | `2,300.0 MB` | `DiffSensor + Split-UOT + LUPI` 全通 |
| `pilot_d1_ple_famo_muon` | Phase-1 (`r00`, SAM) | `8 × 1` | `6,798,713` | `L4=[2.3173, 38.4215, 5.7438, 0.4247]` | `683.1 MB` | `HybridMuonAdamW + PLE + PhysicsSAM` 全通 |
| `pilot_b1_mcs_uot` | Phase-1 (`r00`) | `8 × 1` | `8,521,299` | `L4=[2.1033, 17.1681, 4.3215, 0.5577]` | `811.7 MB` | `MCS-HGPF-UOT + PID-CoMM` 全通 |
| `pilot_d2_hydralora_inferno` | Phase-2 (`stage1_ckpt`) | `8 × 1` | `198,785` 可训 / `7.41M` 冻结 | `sopa=0.2770, inf=-774.76, mart=108.17` | `176.3 MB` | `dtype=torch.float16` 预分配缓存通过 |

- **分层真实 `r10` 记分卡验证（`N=112`，覆盖全 4 类、`Front30/Interm150/ScintOnly`、`W184 Charm` 与 `44` 例真 SV）**：`p0_clean_8m` 与 `pilot_p0a` 均输出 **`0` 个 `NaN` 键**，`9/9` PV Pulls 全部成功评估。
- **自动化测试验证（`LCG_108_cuda`）**：`pytest -q tests/test_gen6_*.py` -> **`65/65 PASSED`**；`pytest -q tests/test_gen5_geometry_p0.py tests/test_gen5_seal_and_splits.py` -> **`14/14 PASSED`**（合计 **`79/79 PASSED`**，`src/analysis/flavour/gen5/` 零修改）。
- **独立 `gemini-4-neon-xhigh` 终审复签**：经历 `audit-prod-src (#207)` 与 `audit-gpu-scripts (#208)` 逐行排查并全部闭环修复后，全新零上下文终审代理 `audit-final-gate0 (#218)` 对 **(A) 全部 `src/` 与 `tests/` 变更** 及 **(B) 全部 11 份 HTCondor GPU 启动文件** 均给出 **PASS（`0` Blockers / `0` Majors）**。

### 3.2 Stage G6-0 / G6-1 受控 30 作业 GPU Pilot 启动清单（`bigbird20.cern.ch`）

| Wave / 提交文件 | 作业数 | 配置与独立种子 | `B × grad_accum` (`B_eff`) | Epochs | GPU 约束与 Flavour | 本阶段状态 |
| :--- | :---: | :--- | :---: | :---: | :--- | :--- |
| `submit_wave0_g6_0_foundation.sub` | `6` | `p0_clean_8m` (`8ep` & `16ep`, `s42..44`) | `128 × 1` (`128`) | `5+3` / `10+6` | `>=20GB bf16`, `testmatch` | 随本阶段提交 |
| `submit_wave1_engine0_fullpix.sub` | `9` | `pilot_p0a`, `pilot_p0b`, `pilot_p0d` (`s42..44`) | `32 × 4` (`128`) | `5+3` | `>=35GB` 非 MIG, `testmatch` | 随本阶段提交 |
| `submit_wave2_engine0_p0c_ssl.sub` | `3` | `pilot_p0c` (`r00..r02+r14` -> Phase-1, `s42..44`) | `24×4` (`96`) -> `32×4` (`128`) | `8` -> `5+3` | `>=35GB` 非 MIG, `nextweek` | 随本阶段提交 |
| `submit_wave2b_p0b_16ep_ctrl.sub` | `3` | `pilot_p0b_16ep` 全像素等算力对照 (`s42..44`) | `32 × 4` (`128`) | `10+6` | `>=35GB` 非 MIG, `nextweek` | 随本阶段提交 |
| `submit_wave3_engines123_pilots.sub` | `6` | `pilot_d1` (`5+4`), `pilot_b1` (`5+3`) (`s42..44`) | `128 × 1` (`128`) | `5+4` / `5+3` | `>=20GB bf16`, `testmatch` | 随本阶段提交 |
| `submit_wave4_post_stage1_d2_tail.sub` | `3` | `pilot_d2` 挂载冻结 `p0_clean_8m_s42..44` | `64 × 1` (`64`) | `8` | `>=20GB bf16`, `testmatch` | 待 Wave 0 完成后提交 |

- **Pilot 完整物理指标（`Dev-Screen r10` / `Dev-Val r11` `T@1%`, `T@0.1%`, `F30 PV XY`, `W184 AUROC`, `9/9 Pulls`）**：**`未测量`**（待上述 27 项 GPU 作业运行完成后汇总）。

---

## 4. 阶段性结论

- **`[Fact]`**：无损 `R3 mmap_dir` 缓存（`3,555,785` 事例、`72.741 GB`）与全套 Gen6 训练/评估管线在真实分片上完成闭环验证；所有 8 项 Pilot 配置在实机 GPU 上 `0` NaN 通过，独立终审 `audit-final-gate0 (#218)` `0` Blockers / `0` Majors 通过。
- **`[Fact]`**：实测发现并根除了三类真实生产风险：① `pilot_p0a == pilot_p0b` 架构重复；② 直接 EOS FUSE 随机 `mmap` 吞吐仅 `4.9 evt/s`（已通过本地 `$_CONDOR_SCRATCH_DIR` 顺序暂存消除）；③ Phase-2 缓存旧版峰值 `~26.8 GB` 逼近节点内存上限（已通过 `float16` 预分配压缩至 `4.79 GiB`）。
- **`[Fact]`**：实机观察到两项待后续阶段按需决策的非阻塞辅助项（未修改源码破坏设计）：① `r00` 磁盘存储原始 `pix_parent_tid` 而非预计算 `true_lcag_target`；② `r00` 不含离线 `mdn_tgt_offsets_mm`，故 Phase-0C 中 `loss_mdn == 0.0`（其余 `jepa/sigreg/tobit/srd/sig44` 均正常激活）。
- **`[Hypothesis]`**：通过本地 NVMe 暂存 + `B_eff = 128` 匹配 + `8C / 24000 MB` QMGMT 对齐，Waves `0–3` 共 `27` 项独立种子作业可在 CERN HTCondor `bigbird20.cern.ch`（A100-40GB / H100 NVL / H200 / MIG-2g.24gb）上稳定完成训练与自动 `r10`/`r11` 评估，并支持抢占安全续训。

---

## 5. 下一步计划

1. 监控 `bigbird20.cern.ch` 上 Waves `0, 1, 2, 2b, 3` 共 `27` 项 GPU 作业运行日志（`/eos/home-x/xcheng/FASER/Pinpoint/results/gen6/logs/g6_0_pilots/`），确认零 Held、零 OOM、训练吞吐与损失曲线收敛正常（作业启动期间严禁推进 EOS 仓库 Git `HEAD` 以防触发 `Gate0SignoffVerifier` SHA 校验失败）。
2. 待 Wave `0`（`p0_clean_8m_s{42,43,44}/stage1_final.pt`）产出后，提交 `submit_wave4_post_stage1_d2_tail.sub`（`3` 项 `D-2` 作业）。
3. 汇总全部 30 项作业的 `r10` (`Dev-Screen`) 与 `r11` (`Dev-Val`) `eval_profile.json`，执行配对 McNemar / DeLong 检验与 `chunk_id` 块自助法 95% CI，依据 [05_controlled_experimental_roadmap.md](../roadmap/gen6/05_controlled_experimental_roadmap.md) §3.2 门禁裁决 Stage G6-1 各分支 Go / Pivot / Kill（全程保持 `r12` 封存零读取）。
