# Stage 343：Phase-0C v3 秩-1 表征塌缩根治、ROCm FP16 数值稳定化与双 PyTorch 独立终审

- **日期**：2026-12-05
- **关联路线文档**：[05_controlled_experimental_roadmap.md](../roadmap/gen6/05_controlled_experimental_roadmap.md)、[07_implementation_ready_technical_design.md](../roadmap/gen6/07_implementation_ready_technical_design.md)
- **前序阶段**：[2026-12-03_stage342_gen6_v2_forensic_remediation_and_relaunch.md](./2026-12-03_stage342_gen6_v2_forensic_remediation_and_relaunch.md)
- **关键诊断归档**：
  - `pilot_a_superjepa_phase0c_amd_fp16_s42/ep6_clean_backup_step47814.pt`（`chmod 0444`, `90M`, `497/497` 有限）
  - `pilot_a_superjepa_phase0c_amd_fp16_s43/ep6_clean_backup_step47814.pt`（`chmod 0444`, `90M`, `497/497` 有限）

---

## 1. 阶段目标

1. 对 Kubeflow MI100 `fp16`（`pilot_a_superjepa_phase0c_amd_fp16_s42`）在 `ep=7/8`（`step=51,800`）爆发永久 `NaN` 与 H100 `bf16`（`pilot_p0c_edmamba_pixjepa_s42`）同步退化执行只读法医根因定位，并在 `0` 浪费前提下止损 `HTCondor 1588092`。
2. 依据主线自监督表征学习与混合精度稳定化文献设计 **Stage 343 Phase-0C v3**，严格满足**主干零参数增删/改名**约束，使已完成的 Wave 0 `p0_clean_8m_s42..44` 与在跑 NVIDIA `bf16` Phase-1/Phase-2 作业保持比特级消融可比性。
3. 在本地 Tesla T4（`fp16`）真实 `r00+r14 -> r10`（`N=2048`）上验证 Phase-0C v3 全部反塌缩与 `fp16` 健康门禁，在 `PyTorch 2.3.1`（`LCG_106_cuda`）与 `PyTorch 2.7.1`（`LCG_108_cuda`）双版本通过全量回归测试与独立 `gemini-4-neon-xhigh` Line-1-to-EOF 终审（`0` Blockers / `0` Majors），完成本地提交并原子刷新 Gate-0 签核。

---

## 2. 工作内容

### 2.1 法医根因与数学机理（`[Fact]`）

- **全舰队 Phase-0C v2 秩-1 塌缩与 ROCm `fp16` 溢出（`#386`）**：
  - 全部 3 路 Phase-0C v2 运行（包括 H100 `bf16` `pilot_p0c_edmamba_pixjepa_s42` 与 MI100 `fp16` `pilot_a_superjepa`）均在预训练中发生严重表征塌缩：`z_event_trunk` 有效秩 **`erank = 1.1 / 256`**、参与比 **`PR = 1.0 / 256`**、死亡维度 **`45..84 / 256`**、非对角余弦相似度 **`cos_sim = 0.990..0.993`**、`S0/S1 = 20.5`（`58.05 / 2.83`）；MoE 门控塌缩至 **`[0.0025, 0.0114, 0.0133, 0.9728]`**（`97.3%` 单专家 Expert-3）。
  - `pretrain_phase0c.py` 忽略 YAML 超参（硬编码 `wd=2e-4` 替代 `1e-2`、`lr=1.5e-3` 替代 `1e-3`、`grad_clip=5.0` 替代 `2.0`、`warmup=0.05` 替代 `0.08`），推高 `heads.in_proj.4 l2 = 116..209`、`SwiGLUFFN` 激活至 `39,008`（逼近 `fp16` `65,504` 上限）、`_PAFlatFormerBlock` FFN 至 `37,920`，叠加 `ple_film_heads.py:527` `SoftmaxBackward0` `±inf -> NaN` 与无上限 `GradScaler`，最终在 ROCm `fp16` 击穿权重。
- **秩-1 径向尖峰漏洞数学机理（`#390`）**：
  - `l_jepa` 无 `.detach()` 且无 EMA 目标编码器，同时作用于 $z / \|z\|_2$（对正径向尺度 $\alpha(x)=\|z(x)\|_2$ 完全盲目），而 `RegimeSIGRegLoss` 作用于未归一化原始 `z_event_trunk` 且漏乘 Epps–Pulley 样本数因子 $N$（全零塌缩代价仅 `0.08 × 0.1631 = 0.0130`，被 `l_jepa` `2.000` 压倒 `150×`）。于是网络利用 $z(x) = \alpha(x) v_0$ 使 `l_jepa -> 0.000`、`cos_sim -> 0.993`、`erank -> 1.1`，并靠把 1D 径向范数拉爆到 `58×` 满足 `SIGReg` 投影方差，反过来直接诱发 `fp16` 溢出。
  - 此外 `pretrain_phase0c.py` 漏接 `router_z_loss` 与 MoE 负载均衡项，硅掩码造成的 `o_route` 偏移迫使路由器把单一专家推向 `97.3%`；且 `latest.pt` 覆写前无有限性校验。

### 2.2 文献依据与零主干参数变动修复（9 个源码/测试文件）

| 核验文献（作者、年份、arXiv ID） | Stage 343 落地机制 |
| :--- | :--- |
| **I-JEPA** (*Assran et al., CVPR 2023*, `2301.08243`)；**V-JEPA 2** (*Assran, Bardes et al., 2025*, `2506.09985`) | `pretrain_phase0c.py` 引入 EMA 目标编码器（$\tau: 0.996 \to 0.9995$，仅在有效 `did_step` 更新并持久化 `ema_model_state_dict`）+ LayerNorm 目标 + Smooth-L1 预测器（去除 `F.normalize`），并补齐局域 `l_cal_jepa`（`st_h`）与 `l_si_jepa`（按 `has_si_tgt & has_si_ctx` 门控）。 |
| **LeJEPA / SIGReg** (*Balestriero & LeCun, 2025*, `2511.08544`) | `losses_and_opt.py` 为 `RegimeSIGRegLoss` 增加 `scale_by_n=True` 恢复精确 $N \cdot \text{EP}$ 标度并在 `out_full` / `out_ctx` 上对称施加。 |
| **VICReg** (*Bardes et al., ICLR 2022*, `2105.04906`)；**DINOv2 KoLeo** (*Oquab et al., 2023*, `2304.07193`) | `losses_and_opt.py` 新增 `VICRegStdCovLoss(gamma=1.0)` 与 `KoLeoLoss`（含 `bsz==0` 保护）；`Phase0CPretrainWrapper` 内置零同步非持久化 `M=32` 队列消除小批 Wishart 秩上限，防 `dead_dims` 与余弦塌缩。 |
| **Switch / ST-MoE / DeepSeek-V3** (`2101.03961` / `2202.08906` / `2412.19437`) | `ple_film_heads.py` / `unified_gen6.py` 暴露可微 FP32 `moe_weights`；`pretrain_phase0c.py` 接入 `l_router_z` 与按 `mtl_head_mode` 分支的 `_moe_load_balance_loss`（`clean_moe_54st` 锚定 `o_route[:, :4]`，`observable_film_ple` 锚定 `[0.2, 0.2, 0.2, 0.4]`）。 |
| **Mixed-Precision FP16** (*Micikevicius et al., ICLR 2018*, `1710.03740`) | `mcs_hgpf_uot.py`、`silicon_fullpix.py`、`ple_film_heads.py` 新增 PyTorch `2.3.1` / `2.7.1` 双兼容 `_is_fp16_active`（仅 `fp16` 生效、`bf16`/`fp32` 严格比特级无操作）的 FP32 保护；`config.py` 修复 `select_gen6_amp_dtype` 的 `2.3.1` `TypeError` 回退并保留 `hip` 优先短路；`pretrain_phase0c.py` 与 `train_phase1_wsd.py` 新增 `GradScaler` `8192.0` 上限（含续训）、`isfinite(total_norm)` 跳过、`latest.pt` 覆写前有限性保护，以及每 `log_every` 步零同步环形缓冲健康遥测（`erank/PR/dead/cos_sim/moe/scale/max_act`）。 |

### 2.3 集群止损、资源解锁与归档记录（`[Fact]`）

- **HTCondor `1588092` 零浪费止损**：取消仍处 `Idle` 的 `1588092.1..2`（`pilot_p0c_edmamba_pixjepa_s43..44`），`0` GPU 秒浪费；健康 Phase-1/Phase-2 集群（`1588090, 1588091, 1588093, 1588094, 1588218`）全程未受干扰。
- **Wave 4 `1588218`（`pilot_d2`）解锁 `H100L MIG 1g.12gb`**：经 T4 实测 `pilot_d2` 峰值保留显存仅 `2.69 GB`（占 `10.56 GB` 的 `25.4%`）、765k 事例 FP16 缓存 `4.785 GiB`（总峰值 RSS `~8.2–9.7 GiB`）、暂存磁盘 `15.3 GB`；原地 `condor_qedit` 为 `5C / 15000 MB / 25 GiB / GlobalMemoryMb >= 10000` 后，3 项 `1588218.0..2` 全部成功匹配 `b9pgpun101/109/108`（`H100L MIG 1g.12gb`）并稳定运行；18 项 `Idle` Phase-1 作业同步下调至 `6C / 18000 MB` 降低 `25%` 公平份额 CPU 计费。
- **不可变归档备份与清单准备**：为 `pilot_a_superjepa_phase0c_amd_fp16_s42` 与 `s43` 均完成 `chmod 0444` 锁定 `ep6_clean_backup_step47814.pt`（`epoch=5, step=47814, 497/497` 有限）；已通过独立审计的 Kubeflow 清单 `kf_nv_p0c_s42_h100_94gb.yaml`（`#356`）、`kf_nv_p0c_s42_rtx6000_96gb.yaml`（`#363`）与 `kf_amd1_pilot_a_p0c_s44.yaml`（`#374`）留在 `~/condor/Pinpoint/gen6_kubeflow/` 待命。

---

## 3. 详细数据

### 3.1 Phase-0C v2（塌缩）vs Phase-0C v3（Tesla T4 `fp16` 500 步实片 `r00+r14 -> r10 N=2048`）（`[Fact]`）

验证产物：`/tmp/stage343_verify/t4_health_report_final.json`（`pilot_a_superjepa`, `bs=16`, `--no-reuse`, YAML 对齐 `wd=1e-2, lr=1e-3, clip=2.0`）：

| 健康指标 | Phase-0C v2（`#386` 实测塌缩） | Phase-0C v3（T4 `fp16` 500 步 `r10 N=2048`） | 门禁要求与判定 |
| :--- | :---: | :---: | :---: |
| `erank(z_event_trunk)` | `1.1 / 256` | **`27.35 / 256`** | `>= 16.0` **PASS** |
| `PR(z_event_trunk)` | `1.0 / 256` | **`18.48 / 256`** | `>= 8.0` **PASS** |
| `dead_dims` (`trunk / st_h / trk_feat`) | `45..84 / — / —` | **`0 / 0 / 0`** | `== 0` **PASS** |
| 非对角平均 `\|cos_sim\|` | `0.990..0.993` | **`0.1930`** | `<= 0.45` **PASS** |
| `S0 / S1` 与维度 `std (min/med/max)` | `20.5` | **`1.05`** / **`0.578 / 0.755 / 1.000`** | `S0/S1 <= 5.0` **PASS** |
| `moe_gate_mean` / `router_z` | `[0.0025, 0.0114, 0.0133, 0.9728]` | **`[0.1324, 0.1046, 0.5309, 0.2321]`** / **`0.0794`** | `min>=0.05, max<=0.65` **PASS** |
| FP16 `max_act` (`heads / topodecay / si`) | `39,008 / — / 37,920` | **`4.625 / 10.92 / 7.14`**（`0` NaN） | `< 2,000` **PASS** |
| `heads.in_proj.4` (`l2 / max`) 与 `GradScaler` | `116..209 / — / 131k+` | **`10.35 / 0.128`** / **`scale = 1024.0`** | `<= 25 / <= 2.5 / <= 8192` **PASS** |
| 真实物理拟合（`tobit` / `sig44 top1`） | `—` | **`tobit 7.75 -> 2.38`**, **`sig44_top1 = 28.47%`** | `sig44 > 10%` **PASS** |

### 3.2 双 PyTorch 回归测试、零参数不变性与双轮独立审计（`[Fact]`）

- **双 PyTorch 全量 `pytest tests/test_gen6_*.py`**：
  - `LCG_106_cuda`（PyTorch `2.3.1` ROCm API 等效环境）：**`84/84 PASSED`**（`431.74 s`）。
  - `LCG_108_cuda`（PyTorch `2.7.1` CUDA 生产环境）：**`84/84 PASSED`**（`435.51 s`）。
- **14/14 配置零主干参数与比特级不变性**：全部 14 份 `roadmap/gen6/configs/*.yaml` 相对 `8de98fe` 的 `config_sha256`、`state_dict` 键/形状/dtype、`n_params`、`n_buffers` **100% 一致**；FP32 与 `autocast(bfloat16)` 前向/反向 **`max_abs_diff == 0.0`**；`src/analysis/flavour/gen5/` 差异 **`0` 字节**。
- **独立 `gemini-4-neon-xhigh` 双轮终审**：首轮 `audit-stage343-p0c (#412)` 检出 1 Blocker（PyTorch 2.3.1 `autocast` API 兼容）+ 2 Majors（遥测 NaN 行保护、`observable_film_ple` 负载均衡目标）+ 5 Minors；全部修复后，全新零上下文复审代理 `audit-stage343-v2 (#422)` 给出 **UNCONDITIONAL PASS（`0` Blockers / `0` Majors / `0` Blocking Minors）**。
- **未测量项**：
  - Stage 343 Phase-0C v3 完整 8-epoch 预训练及下游 Phase-1 微调在 `r10`/`r11` 上的完整物理记分卡：**`未测量`**（待重启集群训练完成后产出）。
  - `NVIDIA-RTX-PRO-6000-Blackwell-Server-Edition`（`sm_120`）实卡 PTX JIT 兼容性：**`未测量`**（`ml-prod` 唯一 Blackwell 节点探测时满载 `1 Insufficient nvidia.com/gpu`）。

---

## 4. 阶段性结论

- **`[Fact]`**：Phase-0C v2 的 MI100 `fp16` 崩溃与 H100 `bf16` 隐性表征塌缩同源——均为 L2 归一化 JEPA 与原始空间无 $N$ 缩放 SIGReg 的秩-1 径向尖峰漏洞、缺失 EMA/stop-grad 与 MoE 正则、以及忽略 YAML `wd=1e-2` 所致。
- **`[Fact]`**：Stage 343 Phase-0C v3 在不改动 `PinpointGen6UnifiedNet` 任何参数/缓冲的前提下彻底根除了秩-1 塌缩与 FP16 溢出（`erank 1.1 -> 27.35`, `cos_sim 0.993 -> 0.1930`, `dead_dims = 0/0/0`, `max_act = 4.625`, `0` NaN），通过双 PyTorch `84/84` 测试与 `audit-stage343-v2 (#422)` 终审。
- **`[Hypothesis]`**：重启后的 Phase-0C v3（MI100 `pilot_a_superjepa` 与 NVIDIA `pilot_p0c_edmamba_pixjepa`）将在完整 8 epoch 内保持高秩表征、4/4 MoE 均衡与 `0` NaN，并在下游 Phase-1 微调中把无标签 `r14` 预训练红利转化为可测的 `r10`/`r11` 物理指标提升（以实际集群评测为准）。

---

## 5. 下一步计划

1. 本次本地提交后 1 秒内原子刷新 `/eos/home-x/xcheng/FASER/Pinpoint/results/gen6/pre_train_audit_signoff.json` 并执行 `Gate0SignoffVerifier` 实机校验（确保正在排队/启动的 HTCondor Phase-1/Phase-2 作业零中断）。
2. 待 Kubeflow OIDC 刷新后，止损清理旧版塌缩的 3 路 Phase-0C v2 Kubeflow 作业并立即以 Stage 343 Phase-0C v3 重启 `pilot_p0c_edmamba_pixjepa_s42`（优先尝试 `H100 NVL 94GB > RTX PRO 6000 Blackwell 96GB > H100 MIG 3g.47gb`）及 MI100 `pilot_a_superjepa` `s42/s43/s44`，并在确认启动脚本无覆盖参数后重新提交 HTCondor Wave 2 `pilot_p0c_edmamba_pixjepa_s43..44`。
3. 持续跟踪在跑的 HTCondor Wave 4 `1588218.0..2`（`pilot_d2`）与 Wave 1 `1588091.0..2`（`pilot_p0a`）产出 `r10`/`r11` `eval_profile.json`（全程保持 `r12/r13/r15/r>=16` 零读取）。
