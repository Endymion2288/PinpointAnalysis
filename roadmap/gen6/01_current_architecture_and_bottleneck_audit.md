# Pinpoint-Gen6 现状架构与瓶颈深度审计报告（Deliverable 1）

- **审计基准与对象**：`src/analysis/flavour/gen5/` 全量源码、`roadmap/gen5/*.yaml`、`src/analysis/flavour/{s4,nextgen,gen4}/` 历史源码、`workbook/2026-11-13_stage97*` 至 `2026-12-02_stage337*`、`/eos/home-x/xcheng/FASER/Pinpoint/Pinpoint_G4`（HEAD `48a9e3d` vs 官方 Bonn `MC 10085–10088` 基线 `dbbdb51`）及非封存训练 JSON/日志与 Parquet 索引（`r <= 14`）。
- **盲态与封存合规声明**：本审计全程严格只读，对封存评估集 **`Cal-A`（`r in {16,17}` / `shards/100..109`）、`Cut-B`（`r in {18,19}` / `shards/110..124`）、`Confirm`（`shards/125..149`）、`sealed_truth_meta/`** 以及原始 `dev_holdout_csr.npz` / `dev_holdout_index.parquet` / `holdout_r15_preds.npz` 访问次数严格为 **`0`**；所有 `r == 15` 数值仅引自 Stage 337 已解封报告与聚合摘要 `step4d_holdout_r15_results.json`、`cache_manifest.json`，严禁用于超参搜索或选型。
- **认识论与度量标签规范**：全文严格区分 **`[已实证事实 / Verified Fact]`**（源码、运行日志、非封存实测直接证实）、**`[混杂或未验证声明 / Confounded or Unverified]`**（存在未控制混杂变量或文档-代码不符）与 **`[研究假设 / Hypothesis]`**（面向 Gen6 的机理推论与预期收益）；凡未实测项（如精确 FLOPs、封存集指标）一律显式标注 **`未测量`**。

---

## 0. 执行摘要：六大核心诊断问题裁决总览

| 核心问题 | 一句话核心裁决 | 决定性源码 / 统计证据 |
| :--- | :--- | :--- |
| **Q1. E5-0B 真实性能瓶颈在哪？** | **架构瓶颈**集中于 `3×256d` 全局池化跨模态融合与离散启发式前端；**功能 Bug** 集中在 `e2_interm[:18]`、`spec_inbore_feat` 缺失、`pix_parent_tid` 缺失、`FastMTT_4d` 公式与失效 `INFERNO`；**物理迁移隐患**集中在 `dbbdb51` 闪烁体 time-walk 伪影、无涂抹磁谱仪、双重饱和与低估 `~900×` 的 `PixDark` 审计。 | `ec2_spconv_lca.py:603-715`、`unified_spconv_moe_pvsi.py:431-491,2234`、`calorimeter_desat.py:1293-1305`、`build_csr_cache_rdf.py:445-447`、`Pinpoint_G4@dbbdb51:ScintSD.cc:281-288 (L284-286)`、`FaserSD.cc:46` |
| **Q2. 物理极限 vs 架构 vs 优化 vs 数据 vs 目标的边界？** | **`ScintOnly_obs`（`75.7%` 观测事例；全部无局域硅几何区占 `90.2%` 事例）**首要受限于**数据规模**（尚余 `1.75M` 未用非硅 bulk）与**容量/步数**（`7.78M` / `8 ep`），尚未撞顶物理极限；**`Front30`（3.38% 事例）**标签已 100% 用满，首要受限于**微顶点与跨模态表征架构**（距 `E2-I` 上界尚有 `24.4 pp`）；**训练效率**存在 `3.5×–6.0×` 工程浪费（H100 MIG 仅 `245 evt/s`、`15.8%` VRAM）。 | `Dev-Train` 仅用 `800k/2.55M`（`Kish N_eff = 267k`）；`200k→400k→800k` 保持 `+3.75 / +3.94 pp` 陡峭斜率；`e5_0b_800k_s45.json` (`3,250 s/ep`, `520 ms/step`, `7.42 GB`) |
| **Q3. 哪些模块近饱和、哪些尚有大空间？** | **近饱和**：`RN-LA` 主损失、`Bag5ResMLP` 鞅框架（注：旧 `Billoir PV` `0.157 mm` XY 实为 `150 μm` 硬方差地板导致的假饱和，撤除地板可解锁 `5.8–8.7 μm` / `6.0–9.1 μm` 微顶点分辨！）；**高空间**：Priority #1 原生 `20.8 μm` 全像素微顶点与拆簇（`+24.4 pp` 空间）、跨模态局部粒子对齐、`ScintOnly` 全量 `2.55M` 缩放、半解冻尾部微调、真异构预训练家族与 `3.5×–6.0×` 训练加速。 | `r==15` `Head B - Head A = +0.00 pp`；`RegimeSimplexBlenderPhase5` 给 `AttnReg`/`ZeroMHA` 赋权 `0.0%`；`E2-I` `F30 T@1% = 54.77%` vs `30.35%`；`silicon_tracker.py:1265` `150 μm` 硬地板 |
| **Q4. 物理信息在哪些节点被不可逆丢失或泄漏？** | 前端丢失 `pix_parent_tid`、截断 `max_pix=2048`；中端固定 `8 GeV` 几何锥截断 `96→20` 径迹、Stream B `45 mm` 截断与 1D 混池、`e2_interm[:18]` 丢 5/6 中间块；融合层将 3D 探测器压成 `3×256d` 全局向量；末端冻结 `256d` + `L<=2` 锁死尾部。另有磁谱仪零涂抹泄漏与 `dbbdb51` time-walk 伪影。 | `silicon_tracker.py:541-960`、`unified_spconv_moe_pvsi.py:1148-1308`、`fast_rdf_extractor.hpp:994,1027,1160-1188`、`geometry_p0.py:99-100` |
| **Q5. 历史 SSL/JEPA/课程为何失败？哪些值得复活？** | **Stage 328 JEPA** 并非“无 `TrackletOps`”（报告与源码不符），真因是微顶点分支 `~2.0M` **零预训练** + GMM 分辨率硬锁 **`675 μm`** + `71.5% D2` 偏移 + LLRD 饿死底层；**Stage 329 崩塌**元凶是 **`NC+τ→μ` 合成手术**（剔除 `logits13[:,1]` 立即反弹 **`4.92×`**）+ 无 HT 权重硬负过采样 + 冲突损失，而非 SSL-v2。**值得复活**：原生 `20 μm` 跨层/跨模态 `Pure-SSL (r==14)` JEPA、`EC-5` 硅区似然比头（`12.99%`）及等预训练异构家族。 | `pinpoint_ssl_jepa.py:1016-1041,1094-1238,1464`、`run_gen4_ssl_and_tail.py:575-716,883-949`、`upart13_tpauc.py:78-83,665,757`、`stage1_summary.json` |
| **Q6. Gen5 统计声称哪些可靠、哪些混杂？** | **可靠**：`RN-LA` 碾压标量 HT（`+5.41 pp`, $p=1.2\times 10^{-158}$）、`200k→400k→800k` 缩放、`E5-0B` 均值跃升（独立 `s45` 复现 `20.52%`）、`r==15` 零退化（`21.41%`, `Z0_sys,2t = 1.0986σ`）。**混杂/证伪**：“10× 方差压缩”仅源于 `n=2` 独立预训练主干；缺等算力 `12–14 ep` 从头训练对照；“13 模型 4 家族集成”仅激活 9 个同构 `Unified`（4 种子 `E5-0B` 在 `r==15` 6/8 指标反超）；新测出 Pass-1 样本内硬负压低 **`-12.1%`**；`r==15` `Gate 1/2` 仍未通过。 | `e5_0b_800k_s42..45.json`、`nsbi_phase5_closure.py:2824-2854,3265-3275,4167-4186`、Polars 对齐 `pass1_dev_train_scores.parquet` vs `train80k_ht_csr.npz` |

---

## 1. Q1：E5-0B 端到端架构、源码实测瓶颈与 `Pinpoint_G4` 物理审计

### 1.1 E5-0B 实际数据流 vs 名义设计（精确张量维度与缺陷定位）

以下 Mermaid 流程图基于 `PinpointGen5UnifiedNet(use_pretrained_e1=True)` 源码逐行审计与 `B=2` 实测前向追踪绘制。**红色节点**表示源码核验的功能性 Bug、截断或输入死通道；**琥珀色节点**表示关键信息压缩瓶颈或名实不符组件。

```mermaid
flowchart TD
    IN["Pure-Observable Batch (r <= 11)\nscint_grid (B,2,54,40) [uint16 PE, fp16 t] | pix (B,<=2048) [NO pix_parent_tid]\nspec_xy (B,32,2) [UNSMEARED 0 um] | spec_feat (B,24) [14 dead zeros] | global_feat (B,32) [9 dead zeros]"]

    subgraph CAL["Calorimeter Trunk: 2,204,138 params (28.35%) — 0 MHA, 0 BN"]
        E1["E1-E CalorimeterDesat3DEncoder (828,534)\nDAMPE Desat [BUG: double-sat on 48a9e3d] -> Stereo Sinkhorn\n-> W e/h [ARTIFACT: dbbdb51 f_late > 2.5ns] -> NOMAD [BUG: pmu_x=pmu_y=0]"]
        SP["'SpConv' NuGraph2 Stereo Nexus (1,375,604)\nACTUAL: Dense Conv2d + Pre-Mask GroupNorm(8,C) air bias\n-> 2-round 54-st Stereo Nexus -> z_cal(B,256), st_h(B,54,128)"]
        E1 -->|"e_hat(B,2,54,40), z_e1(B,256)"| SP
    end

    subgraph SPEC["Spectrometer Trunk: 296,304 params (3.81%)"]
        SPE["SpectrometerInBoreEncoder\nspec_feat(B,24) + hits(B,32) [UNSMEARED FaserSD.cc:46]\nOut: z_spec(B,256), spec_tok(B,2,256)"]
    end

    subgraph SI["Dual-Stream Silicon Expert (active_si compacted): 1,864,376 params (23.98%)"]
        SA["Stream A: AcornRecoilLCAGStreamA (1,368,782)\n'ACORN' = Pointwise MLP(<=384) [NO graph construction]\n-> Fixed-Cone Tracklets(<=96, 8 GeV, 39 Python loops, >400 kernels)\n-> Highland-Kalman BP(4) [Gaussian, no Brem] -> Billoir GNC PV + PlaneZ\n-> LCAG(20x20x5) [BUG: fallback labels] + FastMTT_4d [BUG: 1-trk, 2x pT, sym mT]"]
        SB["Stream B: RawPixelPETMicroJetStreamB (360,412)\n256+256 Ring around coarse v_anchor (drops r>45mm)\n-> 1D Sort(pl*4+tx+0.5ty) 4:1 Pool(128) -> 2x PET-EdgeConv(k=16)"]
        SF["DualSiFusion + 15%/15% Modality DropPath (135,182)\nOut: z_si(B,256), f30_trk_logits7, f30_rawpet_logits7"]
        SA --> SF
        SB --> SF
    end

    subgraph FUS["Global Pooled Fusion & Top-2 MoE: 2,644,984 params (34.02%)"]
        BF["BOTTLENECK: GatedResidualMultimodalFusion (1,068,112)\nCompresses ALL 3D detectors into 3 global 256d vectors (z_cal, z_si, z_spec)\nZERO track-to-shower or track-to-muon particle-level cross-attention"]
        MOE["4-Regime Observable Top-2 MoE (1,576,872)\nRuns ALL 4 experts densely then masks | E1 Front30 | E3 Scint | E4 InBore\nBUG: E2 Interm150 slices st_h[:, :18, :] -> BLIND to 5/6 intermediate blocks!"]
        BF --> MOE
    end

    subgraph HEADS["Stage-1 Heads (765,607, 9.85%) & Frozen Stage-2 (149,990)"]
        S1["Stage-1 RN-LA Heads: logits7(B,7), probs4(B,4), s_tau(B,), proc5(B,5),\ncharm(B,), v_pv_mm(B,3), scale_pv(B,3), v_sv_mm(B,3), sally_head(3d, UNUSED in NSBI)"]
        S2["FROZEN Stage-2 StratumRoutedNPHeadV3 (149,990, L<=2.0)\nF30(562d)/Scint(275d)/InBore(275d) -> s_np (+0.00pp vs s_tau on r==15)\nBUG: INFERNO has 0 shape syst, discarded proj, wrong InBore priors, min_bin_bg~1e-13"]
        NSBI["Phase-5 Blender & NSBI: AttnReg(0.0%) + ZeroMHA(0.0%) -> 9x Homogeneous Unified\nBag5ResMLP CARL (g_cap=6.25) -> C1 Quad Morph -> Z0_sys,2t = 1.0986s (r==15)"]
        S1 --> S2 --> NSBI
    end

    IN --> CAL
    IN --> SPEC
    IN --> SI
    E1 -->|"recoil_pt_xy, cov_pt, e_cal_sum"| SA
    CAL --> BF
    SPEC --> BF
    SI --> BF
    CAL -->|"st_h(B,54,128)"| MOE
    SI -->|"z_si, lcag_stats(24), fast_mtt_4d(4)"| MOE
    MOE --> S1

    style E1 fill:#fde2e2,stroke:#c0392b,stroke-width:2px
    style SA fill:#fde2e2,stroke:#c0392b,stroke-width:2px
    style MOE fill:#fde2e2,stroke:#c0392b,stroke-width:2px
    style S2 fill:#fde2e2,stroke:#c0392b,stroke-width:2px
    style BF fill:#fff3cd,stroke:#d35400,stroke-width:2px
    style SP fill:#fff3cd,stroke:#d35400,stroke-width:2px
    style SB fill:#fff3cd,stroke:#d35400,stroke-width:2px
    style SPE fill:#fff3cd,stroke:#d35400,stroke-width:2px
```

### 1.2 输入数据契约、关键张量形状与精确参数分解 `[已实证事实 / Verified Fact]`

1. **CSR 输入契约与量化精度（实测 `train80k_ht_csr.npz`, `r <= 9`, `N = 80,000`）**：
   - **量能器**：CSR 均值 `1,445` active bars/事例（占 `4,320` 逻辑单元的 `33.4%`）；`bar_pe_sat`（`uint16`, `[0, 14400]`）、`bar_time_ns`（**`float16`**，分位数 `[0, 1%, 5%, 50%, 95%, 99%, 100%] = [-1.0, 0.736, 1.295, 4.969, 63.81, 1192.0, 24496.0] ns`，5 ns 处量化步长 `0.004 ns`，1000 ns 处 `0.5–1.0 ns`）、`bar_station`（`uint8`, `0..53`）、`bar_view_idx`（`uint8`）。由 `Phase2CSRLoader._build_one_batch` 在 CPU 散射为稠密网格 `scint_pe_grid / scint_time_grid / scint_valid_grid (B, 2, 54, 40)`。
   - **硅像素**：CSR 均值 `986` kept clusters/事例（提取硬上限 `N_MAX_CLUSTERS = 4096`，loader 截断 `max_pix = 2048`）；`pix_col_q / pix_row_q`（`uint16`, `0.25`-pixel 定点 $\approx 5.2\,\mu\text{m}$ -> `pix_xyz_mm (B, L_p, 3)`）、`pix_edep_mip`（`float16`, `MIP`）、`pix_plane`（`uint8`, `0..14`）、`pix_n_pix`（`uint8`）。**`pix_parent_tid` 未存入训练 CSR**（仅存 `pix_origin [uint8]` 与 `pix_dom_tid [int32]`）。
   - **磁谱仪与全局特征**（`run_phase1_e1_ladder.py:237-274`）：`spec_xy_mm (B, 32, 2)`、`spec_station (B, 32)`（CSR 均值 `5.66` hits/事例，无涂抹 `mm`）；**`spec_feat (B, 24)` 的 `10..23` 列（58.3%）永久为 `0.0`**；**`global_feat (B, 32)` 的 `23..31` 列（28.1%）永久为 `0.0`**；`o_route (B, 8)`（4 域 one-hot + 4 观测量）、`v_anchor_mm (B, 3)`、`regime_obs_id (B,)` $\in \{0,1,2,3\}$。

2. **核心中间张量精确维度与物理单位（`PinpointGen5UnifiedNet.forward()` 实测）**：

| 张量名 | 精确 Shape | Dtype | 物理含义与单位 |
| :--- | :--- | :--- | :--- |
| `scint_pe_grid` / `scint_time_grid` | `(B, 2, 54, 40)` | `float32` | 2 视图（XZ/YZ）× 54 站 × 40 条；饱和 PE / 相对时间 `ns` |
| `cal_e_hat_grid` / `cal_e_hat_sum_mev` | `(B, 2, 54, 40)` / `(B,)` | `float32` | DAMPE 退饱和条能量 `MeV` / 总沉积能量 `MeV` |
| `cal_pt_had_gev` / `cal_cov_pt_gev2` | `(B, 2)` / `(B, 2, 2)` | `float32` | 量能器可见强子横动量 `GeV` / 异方差协方差 `GeV^2` |
| `cal_kin_vec_pred` / `cal_cos_philH` | `(B, 5)` / `(B,)` | `float32` | NOMAD `[log1p(E_vis), log1p(E_had), log1p(E_lep), pt_had_x, pt_had_y]` / $\cos\phi_{\ell H}$ |
| `acorn_u_src`, `acorn_v_dst` | `(B, <=384, 24)` | `float32` | ACORN 逐点有向双度量嵌入（无图消息传递） |
| `si_trk_cl_idx` / `si_trk_d0_mm` / `si_trk_sigma_ip_mm` | `(B, 96, 3)` / `(B, 96)` / `(B, 96)` | `int64` / `float32` | 最多 `96` 条固定锥径迹段索引、相对 Billoir PV 碰撞参数 `mm` 与不确定度 `mm` |
| `si_lcag_logits` / `lcag_stats` / `fast_mtt_4d` | `(B, 20, 20, 5)` / `(B, 24)` / `(B, 4)` | `float32` | Top-20 径迹对 5 类谱系矩阵 / C4 Bayes 校正 24d 统计 / 4d 闭式 FastMTT |
| `z_cal`, `z_si`, `z_spec`, `z_fuse` | `(B, 256)` | `float32` | 模态与融合全局表征（`z_si = DualSiFusion(z_si_trk[128], z_si_rawpet[128])`） |
| `logits7` / `probs4` / `proc5_logits` / `v_pv_mm` | `(B, 7)` / `(B, 4)` / `(B, 5)` / `(B, 3)` | `float32` | 7 细类 / 4 味概率 / 5 背景对数似然比初值 / 主顶点 `mm`（配 `scale_pv_mm (B,3)`） |

3. **逐参数核验分解表（与 `e5_0b_800k_s42..45.json` `n_params: 7775409` 逐字节一致）**：

| 模块层级 | 参数量 | 占 E5-0B 骨干比例 | 子模块细目与 MHA / BN 计数 |
| :--- | ---: | ---: | :--- |
| **`cal_encoder`（总计）** | **2,204,138** | **28.35%** | **0 MHA, 0 BN**（仅 `GroupNorm`/`LayerNorm`） |
| ↳ `.e1_cal`（`CalorimeterDesat3DEncoder`, `d_out=256`） | 828,534 | 10.66% | `desat 178,785` + `eh_comp 234,483` + `nomad_fuse 135,450` + `cal_out_proj 134,160` + `kin_head 80,247` + `zone_tok 33,024` + `stereo 28,519` + `nomad_tok 3,610` |
| ↳ `SpConvNuGraph2` 稠密 Conv2d + 2-round Nexus | 1,375,604 | 17.69% | `nexus_convs 363,520` + `out_proj 302,114` + `xz/yz_s1 192,800` + `xz/yz_refine 192,800` + `nexus_ffns 149,248` + 其余 `175,122` |
| **`si_encoder`（总计）** | **1,864,376** | **23.98%** | **0 MHA, 0 BN** |
| ↳ `.stream_a`（`AcornRecoilLCAGStreamA`） | 1,368,782 | 17.60% | `lcag 478,092` + `rel_enc 349,346` + `acorn 149,841` + `kalman_fg 141,832` + `event_out_proj 86,056` + `pv_sv_fitter 52,589` + `post_pv 34,304` + `plane_ctx 28,416` + 其余 `48,306` |
| ↳ `.stream_b`（`RawPixelPETMicroJetStreamB`） | 360,412 | 4.64% | `pet_ffns 198,656` + `pet_layers 59,648` + `out_proj 58,496` + `pix_in/tok 36,234` + `desc40_proj 6,864` + 其余 `514` |
| ↳ `DualSiFusion` (`cross_mlp`, norm, 2 aux cls heads) | 135,182 | 1.74% | `cross_mlp 132,096` + `f30_trk/rawpet_cls_head 2,318` + `dual_out_norm 512` + gates `256` |
| **`spec_encoder`（`SpectrometerInBoreEncoder`）** | **296,304** | **3.81%** | `sum_mlp 147,056` + `tok_inbore/nonbore 131,584` + `hit_mlp 17,664` |
| **`base_fusion`（`GatedResidualMultimodalFusion`）** | **1,068,112** | **13.74%** | `blocks[0..1] 593,408` + `stem 274,512` + 3× 双线性门控 `198,912` + `out_norm 512` + 门控标量 `768` |
| **4-Regime Observable Top-2 MoE + `moe_res_gate`** | **1,576,872** | **20.28%** | `E1 309,314` + `E2(+conv) 448,144` + `E3(+deep) 483,356` + `E4 310,858` + `top2_router 17,748` + `expert_aux 7,196` + `moe_res_gate 256` |
| **Stage-1 任务头（总计）** | **765,607** | **9.85%** | `pv_head_si 169,886` + `pv_head_scint 169,886` + `cls_stem 141,640` + `f30_cls_head 141,375` + `sv_head 71,364` + `sally_head 68,115` + `proj_7/5/charm 3,341` |
| **E5-0B 骨干合计** | **7,775,409** | **100.00%** | 伴随族：`E5AttnRegTwinNet` **`7,996,945`**（3 MHA）、`E5ZeroMHAMoENet` **`8,106,097`**（0 MHA） |
| ➕ Stage-2 `StratumRoutedNPHeadV3`（部署附加） | **149,990** | — | `head_front30 (74,870)` + `head_scintonly (37,560)` + `head_inbore (37,560)`；部署总计 **`7,925,399`** |
| ➕ Phase-0B `RelationalPretrainHeads`（预训练后丢弃） | **289,133** | — | `kin_flow (85,044)` + `flight (70,457)` + 4× `InfoNCE proj (133,632)` |

4. **四阶段训练流水线核心配置**：
   - **Stage 0（Phase-0B 预训练，`phase4/phase0b_relational_pretrain.py`）**：`s42..44` 复用 Phase-4 单份 `400k` 6-ep 主干 `e5_0b_s42_relational_trunk.pt`（加载 741 键，刷新 39 分类/路由键）；仅 `s45` 在 `train800k` 跑 **4 ep**（H100 MIG `6,938 s = 1.93 h`, `5,683 MB`）；`AdamW(lr=1e-3, wd=2e-4)`，Cosine，`bs=128`。
   - **Stage 1（RN-LA 微调 + SWA，`phase5/train_phase5_800k.py`）**：`train800k_ht_csr.npz`（`Front30 86,112` / `Scint+Interm 571,046` / `InBore 142,842`），`AdamW(lr=1.5e-3, wd=2e-4)`，`e1_cal` 冻结 1 ep 后以 `0.15× lr = 2.25e-4` 解冻，8 ep（`6,250` steps/ep, `bs=128`, `grad_clip=5.0`），末 3 ep（`[6,7,8]`）等权 SWA。主损失 `l_primary` = `menon_logit_adjusted_ce(..., marginal_7_to_4=True)` + `0.15 * symmetric_focus_process_ratio_loss` + `0.18 * charm_bce`（`pos_weight=3.0`）+ `0.40 * f30_aux_ce` + `0.15 * (f30_trk_ce + f30_rawpet_ce)`；辅助损失受 `PerBranchEMAGradCapper(cap_ratio=0.50, every=8)` 约束（`aux_pv 0.25` [前 3 ep 叠 `0.35*SmoothL1`]、`aux_sv 0.10`、及 `0.25×` 的 7 个内部物理辅损）。
   - **Stage 2（冻结尾部头 + EB 校准，`rn_la_and_stage2.py:825-931`）**：在 `800k` 冻结特征上分 3 层训练 `StratumRoutedNPHeadV3`（双带 `[1%, 0.1%]` FPR RU-KL-DRO, `band_alphas=(0.55,0.45)`, `lambda_kl=1.50`, 65,536 `HTScoreBank`, `12 ep`, `bs=1024` + `enable_inferno=True, lambda_inferno=0.08`），在 `Dev-Screen` 拟合 `4×3` EB PV Pull。
   - **Stage 3（Phase-5 集成与 ATLAS NSBI，`phase5/nsbi_phase5_closure.py`）**：`Dev-Screen` 锁定 `RegimeSimplexBlenderPhase5` -> `24k` 5-syst 扰动扫描 -> `Bag5ResMLPCARLCalibrator`（5 折 `19->48->24->1`, `0.5*BCE + 0.5*SoftClippedKLIEP`, `g_max_cap=6.25`, `brentq` 精确鞅闭合）-> `AsymmetricQuadraticMorphingRegressor`（$C^1$ 线性外推，24 观测量 + 7 基 I-spline + 2D 张量积）-> `WhitenedQuadraticNSBIEngine`（`2,000` Wilks + `1,000` Hermans SBC）。

### 1.3 文档 / 路线图 / Docstring vs 实际源码差异总表（16 项核验实录）

| # | 文档 / Docstring 声明 | 实际源码 / 实测事实 `[Verified Fact]` | 精确代码位置 |
| :-: | :--- | :--- | :--- |
| 1 | `E5-0B` 含 `SpConvNuGraph2` 稀疏卷积 | 环境未安装 `spconv`/`MinkowskiEngine`；实为稠密 `nn.Conv2d` + **mask 前施加 `GroupNorm(8, C)`**，向占 `66.6%–98%` 的空空气网格注入非零偏置并渗入 `3×5` 卷积核 | `ec2_spconv_lca.py:136-160,336-402`<br>`common_phase2.py:191-218` |
| 2 | `ACORN` 度量学习构图建径迹段 | 无图消息传递的逐点 MLP（截断 384 簇）；径迹段仍由独立固定几何锥 `extract_tracklets_gpu` 生成，ACORN 仅事后拼接 4 标量 + 32d 均值，**无法挽回漏建径迹** | `ec2_spconv_lca.py:462-598`<br>`silicon_tracker.py:541-960` |
| 3 | `expert_e2_interm` 专精 6 个中间 `PinpointBlock` | 硬编码切片 `st_h[:, :18, :]`，对 6 个中间块（站号 `12, 19, 26, 33, 40, 47`）中的 **5/6（站 `19..47`）完全失明** | `unified_spconv_moe_pvsi.py:2234`<br>`models_phase5.py:365,808` |
| 4 | `CalorimeterDesat3DEncoder` 提取磁谱仪 3D 缪子动量 $(p_{\mu,x}, p_{\mu,y}, p_{\mu,z})$ | 查找全仓库从未写入的键 `"spec_inbore_feat"`，导致 NOMAD 头中 **`pmu_x ≡ 0.0`、`pmu_y ≡ 0.0`**，背对背方位角 $\cos\phi_{\ell H}$ 失效 | `calorimeter_desat.py:1293-1305` |
| 5 | `LCAG` 用真实母粒子 ID 监督 5 类衰变谱系 | 训练 CSR 缓存**不含 `pix_parent_tid`**；全量训练退化为 fallback，错标全部 `(PV, weak)` 边为 `parent_daughter`、将双粲（$c\bar{c}$）不同母粒子交叉边错标为 `same_weak_parent` | `build_csr_cache_rdf.py:445-447`<br>`weak_decay_lcag.py:691-706` |
| 6 | `FastMTT_4d` 重建 $\tau$ 质量壳相容度 | (a) 仅 soft-argmax 软选**单条**径迹（破坏 3-prong）；(b) 将总量能器 $p_T$ 与 `p_wk` 直接相加**双重计数**强子 $\tau$ 子体；(c) 对偏态有界 $m_T \le m_\tau$ 施对称高斯惩罚 `((m_t - 1.77686)/0.55)^2` | `unified_spconv_moe_pvsi.py:431-491` |
| 7 | `Phase-0B` 设 `grad_cap_ratio=0.50` 且“刻意排除味分类” | 从未实例化 `PerBranchEMAGradCapper`（死代码）；实际监督了 `rel_flight_l3d`、`true_e_lep_gev`（NC 恒 0）、`origin_head(tau/charm/PV/EM)` 与 `y4==2` 选择分支（`L180`），属强物理真值监督预训练 | `phase0b_relational_pretrain.py:81,151-205,317-362` |
| 8 | Phase-5 `E5-0B` 4 种子 800k 预训练 | `s42/s43/s44` 全部复用单颗 Phase-4 `400k` 6-ep 主干（MI100 FP16），仅 `s45` 在 `800k` 跑 **4 ep**（H100 BF16） | `e5_0b_800k_s42.json:51-61`<br>`e5_0b_800k_s45.json:48-87` |
| 9 | Stage 336/337 宣称“13 模型 4 家族异构集成” | `RegimeSimplexBlenderPhase5` 给 `AttnReg`(2) 与 `ZeroMHA`(2) 在全部 4 域赋权严格为 **`0.0%`**，也不进入 Gate-4；实际生效为 **9 个同构 `PinpointGen5UnifiedNet`** | `nsbi_phase5_closure.py:2824-2854,4173`<br>`phase5_step5c_12model_preview.json` |
| 10 | `phase5_800k_full_closure.yaml:123` 标称 `E5ZeroMHAMoENet 6.80M` / `AttnReg 8.20M` | 实测骨干参数为 **`8.106M`** 与 **`7.997M`**（含 Stage-2 为 `8.256M` / `8.147M`） | `roadmap/gen5/phase5_800k_full_closure.yaml:123`<br>`e5_zeromha_moe_swa_s42.json:22` |
| 11 | `RN-LA` docstring 称 `7-class CE + 0.5 * marginal_7_to_4_ce` | 代码仅调用单次 `menon_logit_adjusted_ce(..., marginal_7_to_4=True)` | `rn_la_and_stage2.py:198` vs `234-241` |
| 12 | 骨干 `sally_head` 输出 3D 物理系统误差切向量服务 NSBI | 回归启发式代理量（第 3 维直接由观测量 `n_kept_clusters` 算出），且 Phase-4/5 NSBI **完全不用它**（列 `1..10` 置零） | `unified_spconv_moe_pvsi.py:1586-1632`<br>`nsbi_phase5_closure.py:1399-1600` |
| 13 | `INFERNO` 优化含率+形系统误差的轮廓显著度 | `shape_morph_up` 从未传入、`inferno_proj` 推理期完全丢弃、三层硬编码相同味占比（把 90%+ $\mu$CC 的 `InBore` 当普通混合层）、空 bin 塌缩至 `2.8e-13`，阻尼项致 `z0_prof (0.0459) > z0_stat (0.0458)` | `rn_la_and_stage2.py:687-697,882-906`<br>`tail_dro_inferno.py:80,371-385` |
| 14 | `geometry_p0.py` 定义真实磁谱仪精度 `17/580 μm` & 去重 `0.1 mm` | 涂抹常量全仓库 **0 引用**，`observables_frontend.py:461` 去重注释下 **无实现代码**；磁谱仪为 0 $\mu$m 理想真值坐标 | `geometry_p0.py:99-100`<br>`observables_frontend.py:461-505` |
| 15 | Stress400 验证 `PixDark = 1e-5` 鲁棒性与 `< 1e-6` 误路由率 | 仅向空槽注入 `18` / `60` 个暗点，相对真实 `48a9e3d` 的 **`16,489` 暗点/事例（~8,200 过阈并淹没 `4096` 截断上限）** 低估 **`~900×`** | `systematics_stress_audit.py:234,394`<br>`fast_rdf_extractor.hpp:1160-1188` |
| 16 | Stage 328 报告称 `PinpointSSL-JEPA` 未嵌入显式 3-hit `TrackletOps` | `pinpoint_ssl_jepa.py:1164-1238` 确有完整调用 `extract_soft_tracklets_batch`、`pairwise_skew_dca_features` 与 Student-t 顶点层；真实缺陷是 SSL 期未预训练该 `~2.0M` 分支 | `stage328` 报告 `L39,L250` vs `pinpoint_ssl_jepa.py:1094-1238` |

### 1.4 `Pinpoint_G4` 探测器物理基线与 `dbbdb51 -> 48a9e3d` 迁移风险审计

1. **核验几何与物理深度**（`DetectorParameters.hh`, `DetectorConstruction.hh/.cc`, `macros/geom.mac`, `geometry_p0.py`）：
   - **世界偏置**：靶区 `X = +82 mm, Y = -7 mm`；磁谱仪中心 `Y = -10 mm`。
   - **前 6 `PinpointBlock`**：每块 `2×5 mm` 钨（`430×430 mm`, `2.85 X_0` W / 含支撑 `2.97 X_0`）+ 1 硅层 + 1 单视图 **X-only** 闪烁体，节距 `30.01 mm`（前 6 块总厚 `17.8 X_0`）。
   - **中后 7 `FortuneBlock` + 6 中间 `PinpointBlock`**：生产宏 `macros/geom.mac` 覆盖 C++ 默认 `numScintLayers=4` 为 **`6`**（每 `FortuneBlock` 含 `12×5 mm` W + 6 对 XY 闪烁体双层，`17.26 X_0`）；中间硅层节距 **`150.01 mm`（`20.23 X_0`）**；全探测器总钨 **`108 × 5 mm = 540 mm W = 154.11 X_0 / 5.43 \lambda_I`**。
   - **15 层硅像素**：6 前 + 6 中 + 3 下游 `IPTPixelLayer`（50 mm 净空）；灵敏面积 `266 × 196 mm`（`12,788 × 8,596` 像素，间距 **`20.8 × 22.8 \mu m`**，厚 `10 \mu m`），**仅覆盖钨板横截面的 `28.19%`**。
   - **量能器与磁谱仪**：`96` 面板（`40` 条 × `10.5 mm` `BC-408`）= `12` X-only 站（`0..5, 12, 19, 26, 33, 40, 47`）+ `42` XY 站 = `54` 因果站（`4,320` 逻辑格，其中 `480` Y-view 槽永久无效）；磁谱仪 3 站 `z = 47.4, 1237.4, 2427.4 mm`，`B_x = 0.57 T`（$BL = 1.36\,\text{T}\cdot\text{m}$），孔径 $r < 100\,\text{mm}$。

2. **`dbbdb51`（官方 `MC 10085–10088`）向 `48a9e3d`（`Pinpoint_G4` HEAD）迁移的四大高危差异**：

| 物理机制 | `dbbdb51`（现役训练集） | `48a9e3d`（物理真值 HEAD） | Gen5 现状与直接危害 `[Verified Fact]` |
| :--- | :--- | :--- | :--- |
| **1. 闪烁体 Time-Walk 伪影（最隐蔽）** | `ScintSD.cc:281-288 (L284-286)` 按 **Geant4 `trackID`** 各抽一次 `Exp(2.1 ns)`；取 bar 最小值后均值服从 $2.1\,\text{ns}/M$（单迹 MIP $\mu$ 有 **30.4%** $> 2.5\,\text{ns}$，20 迹 EM 仅 **~0%**） | `ScintSD.cc:340-382` 改为 bar 级第 3 光电子 Rényi 次序统计量 + `0.15 ns` TTS（单迹 MIP 400 PE 延迟仅 `~0.016 ns`，`> 2.5 ns` 归零） | `fast_rdf_extractor.hpp:1043` 错误按 $N_{\text{PE}}$ 仅扣 `0.005 ns`；`calorimeter_desat.py:691` 将其编码为 `f_late` 喂入网络。向 `48a9e3d` 迁移时该模拟捷径彻底消失，而现有 Stress400 从未扰动时间通道。 |
| **2. SiPM 双重饱和 Bug** | ROOT 输出未饱和 `bar_npe_raw` | `ScintSD.cc:369` 已施加 $14400(1-e^{-N/14400})$ 饱和 | `fast_rdf_extractor.hpp:1027` 与 `observables_frontend.py:332` **无条件二次饱和**，直接跑 `48a9e3d` 会将上限错压至 **`9,102.5 PE`**，导致 `sat_pe_threshold=13800` 0% 触发，彻底瘫痪 `DAMPE` 退饱和！ |
| **3. 硅像素暗噪声 `1e-5` 溢流（低估 `~900×`）** | 0 暗噪声、0 电荷扩散（`96.78%` 单像素簇） | `PixelSD.cc:191-224` 引入 `3 μm` 扩散与 `dark_rate=1e-5` -> 向 ROOT 无噪落盘全部 **`16,489` 个精确等于 `0.000360 MeV` 的暗像素/事例**（仅在旧版 `fast_rdf_extractor.hpp:1160` 离线二次施加 `10 e-` Double-ENC 后才截半剩 `~8,245` 个 / 前 6 层 `~3,300` 个！） | `fast_rdf_extractor.hpp:1160-1188` 先阈值后 `N_MAX_CLUSTERS=4096` 截断，前 6 层暗簇将严重驱逐真实 $\tau$/charm 顶点簇（`PixDark=1e-5` 下 `max_pix=2048` 前段真 $\tau$ 簇丢失 **`76.29%`**）！而 `systematics_stress_audit.py:234,394` 仅向空槽注入 `18` / `60` 点，完全掩盖截断灾难。 |
| **4. 磁谱仪零涂抹泄漏 & 其余物理项** | `FaserSD.cc:46` 零空间误差；空气磁轭；$\tau$ 非极化；旧 Birks | 仍为无涂抹真值坐标；实体 `Sm2Co17` 磁轭；$V-A$ 极化；步长级 Birks（改变 $e/h$） | `TRACKER_SIGMA_X/Y = 0.58/0.017 mm` 零引用（1 TeV $\mu$ 真实相对误差 ~21%，当前 ~0%）；`BirksDR` 仅用已饱和 PE 单调幂律，不改变 $e/h$ 比；`Sm2Co17` 改变 `n_nonbore_hits`。 |

---

## 2. Q2：瓶颈归因分离——探测器物理极限 vs 架构 vs 训练/优化 vs 数据规模 vs 目标函数

### 2.1 分探测区域五维定量瓶颈拆解

综合源码分析与 `200k → 400k → 800k → 800k+Phase-0B` 严格同架构（`PinpointGen5UnifiedNet`, `7.78M`）、同算法（`RN-LA`）的纯净缩放序列，`E5-0B` 的性能瓶颈在不同探测区域呈现高度分化：

#### 纯净同范式缩放轨迹（剔除混杂的 `80k bal_ht`，`Dev-Val r == 11`） `[已实证事实 / Verified Fact]`

| 训练规模 $N_{\text{train}}$（非硅 Kish $N_{\text{eff}}$ / 最大 HT 权重） | `Full T@1%`（增量） | `Full T@0.1%`（增量） | `Full NLL`（增量） | `F30 T@1%`（增量） | `F30 W184 Charm`（增量） |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **`200k`**（`~67k` / `121.9×`, `E4-B`, `2.4M` 曝光） | `10.42%` | `3.23%` | `0.7614` | `17.45%` | `0.8301` |
| **`400k`**（`76.5k` / `43.7×`, `E4-E`, `4.0M` 曝光） | `14.17%` (**`+3.75 pp`**) | `4.83%` (**`+1.60 pp`**) | `0.7276` (**`-0.0338`**) | `20.19%` (**`+2.74 pp`**) | `0.8416` (**`+0.0115`**) |
| **`800k`**（`267.3k` / `12.4×`, `E5-Uni-SWA`, `6.4M` 曝光） | `18.11%` (**`+3.94 pp`**) | `6.96%` (**`+2.13 pp`**) | `0.6879` (**`-0.0397`**) | `24.00%` (**`+3.81 pp`**) | `0.8443` (**`+0.0027`**) |
| **`800k + Phase-0B`**（`E5-0B-800k`, `8.8–9.6M` 曝光） | **`20.53%`** (`+2.42 pp`) | **`8.59%`** (`+1.63 pp`) | **`0.6620`** (`-0.0259`) | **`28.21%`** (`+4.21 pp`) | **`0.8646`** (`+0.0203`) |
| **外推 `1.6M → 2.55M` 全量 `Dev-Train`**（`Kish=2.55M`, `w_max=1.0`） `[研究假设]` | `23–26%` | `10.5–13%` | `0.62–0.64` | `31–35%` | `0.875–0.885` |

#### 五维瓶颈分离矩阵（物理极限 vs 架构 vs 优化/算力 vs 数据 vs 目标）

| 瓶颈维度 | `Full-Target / ScintOnly_obs`（`75.7%` 观测事例；全部无局域硅几何区占 `90.2%` 事例 / `2t` 靶 `~93.7%` 质量） | `Front30_obs`（`3.38%` 事例 / `2t` 靶 `3.12%` 质量） | `InBore-Muon_obs` & `Interm150_obs` |
| :--- | :--- | :--- | :--- |
| **1. 探测器物理硬极限** | **中长期硬天花板（尚未撞顶）**：`77.9%` 纯钨质量区无硅像素，仅 `10.5 mm` 闪烁体条 + `17.26 X_0`/块厚钨，不可见 $c\tau=87\,\mu\text{m}$ 位移；逃逸中微子 + 中性强子 $n/K_L^0$ 漏能 + `1.43 X_0` 簇射涨落锁死物理极限（Stage 326 `ORACLE_TotalVisPzPt` 仅注入精确 2D $(p_z, p_T^{\text{miss}})$ 即令 `BA4` 飙 `+25.5 pp` 至 `78.62%`）；叠加 `dbbdb51` 无 Birks 致 `66–97%` SiPM 饱和。 | **PV 与味鉴别均远未撞顶（旧 `157 μm` 实为 `150 μm` 地板假饱和）**：`Front30` $\tau$ 带电子体中位 `61.3 GeV` 使 1-模组 MCS 仅 `7.3 μm < 20.8 μm` 节距，撤除 `150 μm` 地板后理论 2 平面 IP 分辨达 **`5.8–8.7 μm`**（`6.0–9.1 μm @ 12.505 mm`）；仅 $Z$ 受 `5 mm` 钨板均匀模糊（$\sigma_z \ge 1.44\,\text{mm}$）与 $c\tau(\tau)=87\,\mu\text{m}$ vs $c\tau(D^0)=123\,\mu\text{m}$ 重叠制约。 | `InBore` 孔径受限于 $r < 100\,\text{mm}$ 且真实 SCT 17 μm 涂抹导致 1 TeV 缪子动量误差 `~21%`（可由 `IPT` `0.091–0.155 mrad` 准直显著改善）；`Interm150` 硅层节距 `150 mm`（`20.23 X_0`）对 $>280\text{ GeV}$ 径迹仍具 `<20.8 μm` 精测能力。 |
| **2. 架构瓶颈** | **中高受限**：`7.78M` 参数训练 `800k`（及未来 `2.55M`）明显欠参数化（仅 `~3` 参数/样本）；伪 `SpConv` 含空体素 `GroupNorm` 偏置；缺乏 `Front30 → ScintOnly` 跨模态特权蒸馏。 | **极强受限（首要可突破口）**：`F30 T@1% = 30.35%` 距 Stage 332 硅径迹真值上界 **`E2-I` (`54.77%`)** 仍有 **`24.4 pp`** 巨大鸿沟！根因是 `3×256d` 全局融合丢弃径迹-簇射/径迹-缪子对齐、ACORN 非构图 + 固定 `8 GeV` 锥截断、`pix_parent_tid` 缺失、高斯 Highland 缺韧致辐射建模与错误 `FastMTT_4d`。 | `Interm150` 因 `st_h[:, :18, :]` 硬 Bug 丢失 5/6 中间块；`InBore` 因 `spec_inbore_feat` 缺失导致 NOMAD `pmu_x = pmu_y ≡ 0.0`。 |
| **3. 数据规模瓶颈** | **极强受限（当前首要瓶颈）**：`Dev-Train` 尚有 **`1.75M`（`68.6%`）未采样非硅 bulk 事例**与 **`252k` `Pure-SSL (r==14)`**；`200k→400k→800k` 毫无减速（`+3.75 / +3.94 pp`）；切至全量 `2.55M` 将令 `Kish N_eff` 再飙 **`9.5×`**（`267k → 2.55M`, `w_max = 1.0`）。 | **局部标签已用满，但跨域迁移未饱和**：`86,112` 例 `Front30_obs`（其中真实 $\nu_\tau$ 仅 `6,312` 例、`tau_mu` 仅 `628` 例）自 `400k` 已 `100%` 用满，但单靠非硅大数据与 Phase-0B 迁移仍把 `F30 T@1%` 从 `20.2%` 推至 `30.35%`。 | `Interm150` 全部 `2,088` 例自 `200k` 已 100% 用满；`InBore` 仍有大量未采样 bulk。 |
| **4. 训练与算力瓶颈** | **中等受限（且工程浪费极大）**：`800k` 仅训 `8 ep`（明显欠收敛，加 `4–6 ep` Phase-0B 即跳 `+2.42 pp`）；H100 MIG 上单模型耗时 `9.4h`（仅 `245 evt/s`）严重压制了迭代深度与模型放大；SWA 仅平均余弦末期低步长权重。 | `Front30` 仅占 `800k` 批次 `10.8%`（`13.8` 例/batch），`8 ep` 有效更新不足；`PerBranchEMAGradCapper` 7/8 步取 `min(b_gammas)` 误砍 `acorn`/`lcag`/`sv` 梯度 `~58%`。 | `AttnReg` 在 A100 上因 `.item()` 同步跌至 `96 evt/s`（19.5h），且未获得 Phase-0B 预训练起跑线。 |
| **5. 训练目标与统计头瓶颈** | Stage-1 `RN-LA` 非常健康；但 Stage-2 冻结 `256d` + `L<=2` NP 头在 800k 下增益归零（`+0.00 pp`）；`INFERNO` 缺形状系统误差、输出被丢弃且 bin 塌缩至 `1e-13`；`sally_head` 退化且未被 NSBI 使用；`Gate 2` 极尾被少数 `g>5.0` 事例点爆。 | `Phase-0B` 全局 InfoNCE 每批仅 `~14` 个 `Front30` 正例，迅速退化为粗能量/位置冗余匹配（`loss=0.30`），丢失硅微米独有特征与跨模态协同；`LCAG` 全程走 fallback 错标监督。 | `INFERNO` 把 `~90% μCC` 的 `InBore` 层硬编码为 `54% μCC + 25% NC`，梯度方向彻底错配。 |

### 2.2 计算、I/O 与 GPU 效率深度审计（`~10×–20×` 未达硬件上限） `[已实证事实 / Verified Fact]`

1. **实测硬件吞吐与显存利用率（非封存 Phase-5 JSON 日志与本机探测）**：

| 运行任务 | 实测 GPU 硬件 | `amp_dtype` | 实测 Epoch 耗时（`800k`） | 吞吐（evt/s） | 每步耗时（`B=128`） | 峰值 VRAM（利用率） |
| :--- | :--- | :--- | ---: | ---: | ---: | ---: |
| `e5_0b_800k_s45` | NVIDIA H100 NVL MIG 3g.47gb | `torch.bfloat16` | `3,220–3,288 s`（ep1: `2,720 s`） | **245 evt/s** | **520 ms/step** | `7.42 GB`（**15.8%**） |
| `e5_0b_800k_s42` | AMD Instinct MI100 | `torch.float16` | `5,887–5,915 s`（ep1: `5,037 s`） | **136 evt/s** | **944 ms/step** | `7.35 GB`（**23.0%**） |
| `e5_attnreg_birksdr_swa_s42` | NVIDIA A100-PCIE-40GB | `torch.bfloat16` | `8,324–8,976 s`（ep1: `7,653 s`） | **96 evt/s** | **1,340 ms/step** | `7.56 GB`（**18.9%**） |
| `e5_zeromha_moe_swa_s42` | NVIDIA H100L MIG 1g.12gb | `torch.bfloat16` | `8,204–8,241 s`（ep1: `6,926 s`） | **97 evt/s** | **1,318 ms/step** | `7.49 GB`（**62.4%**） |
| 本机交互节点探测 | NVIDIA Tesla T4 (`sm_75`) | **`torch.bfloat16`（模拟！）** | `未测量` | `未测量` | `未测量` | `bf16(no_emu)=False` |

2. **七大代码级性能瓶颈精确剖析**：
   - **B1（`~2.5×–3.0×` 反向放大的 `PerBranchEMAGradCapper`）**：`rn_la_and_stage2.py:1433-1486` 每 8 步执行 **~10 次** `autograd.grad(..., retain_graph=True)`，更致命的是**其余 7/8 普通步仍将 `aux_sum.backward(retain_graph=True)` 与 `l_primary.backward()` 拆成 2 次完整反向传播**，并额外浪费 ~40% 峰值激活显存。
   - **B2（`extract_tracklets_gpu` 极度 Kernel 碎片化与重复 FP64 DCA）**：`silicon_tracker.py:361,372,625-960` 含 **39 个嵌套 Python 循环**，每批发射 **>400 个小 CUDA kernel**；`gpu_causal_cone_pv_anchor` 每前向触发最多 **22 次 `.any()` 同步**；`unified_spconv_moe_pvsi.py:770,796` 对 `96×96` 径迹对**重复计算两次 FP64 异面线 DCA**（加 `line 291` 对 `20×20` 再算一次）。
   - **B3（全链路高频 `.item()` / `.any()` 主机同步）**：`train_phase5_800k.py:336-337`、`QKNormMultiheadAttention`（`common_phase2.py:283,290`，直接将 `AttnReg` 在 A100 上拖慢至 1.34 s/step）、`StratumRoutedNPHeadV3.forward_v3`（`rn_la_and_stage2.py:687-689`，每前向 3 次 `.item()`）、`phase0b_relational_pretrain.py:186,195`。
   - **B4（Tesla T4 模拟 BF16 陷阱）**：`_amp_dtype_for_device` 未传 `including_emulation=False`，在 `sm_75` T4 上错误开启软件模拟 `bf16` 错失硬件 FP16 Tensor Core（65 vs ~8 TFLOPS）。
   - **B5（CPU 串行加载 + 无 Pinned Memory）**：`Phase3CSRLoader`（`rn_la_and_stage2.py:1128-1209`）用 2 线程 Python 逐事件构建稠密 `(B,2,54,40)` 网格且无 `pin_memory()`，令 `.to(device, non_blocking=True)` 退化为同步拷贝；应将紧凑 CSR 传至 GPU 端单次向量化 `scatter_`（PCIe 流量降 >3×）。
   - **B6（无 `torch.compile` + 冗余 `grad_checkpoint`）**：全仓库未启用 `torch.compile`；`SpConvNuGraph2CalEncoder`（`ec2_spconv_lca.py:348`）在仅占 15.8% VRAM 时强制开启 `grad_checkpoint`，白耗 ~30% 前向重算。
   - **B7（稠密 4-Expert MoE 浪费 + 零权重模型推理浪费）**：4 专家全批跑满再乘 Top-2 掩码（50% 专家 FLOPs 浪费）；Phase-5 对 4 个权重 `0.0%` 的伴随模型多花 ~30% 推理与扰动算力。

3. **Gen6 量化提速预估 `[研究假设 / Hypothesis]`**：不改物理任务，仅修复 B1（单次融合反向 / `O(1)` FAMO，**1.8×–2.2×**）、B2+B3+B6（清零同步 + 合并 DCA + 关冗余 checkpoint + 替换 39 循环，**1.6×–2.2×**）、B4+B5+B7（GPU 端 scatter + `pin_memory` + `torch.compile` + `bs=256/512` + 稀疏路由 MoE，**1.5×–2.0×**），考虑木桶效应综合保守预计实现 **3.5×–6.0× 端到端训练加速**（H100 MIG 800k 8-ep 从 `7.1 h` 压至 `~1.2–2.0 h`），释放 `20M–40M` 主干与 `2.55M` 全量流式训练预算。

---

## 3. Q3：模块饱和度评估与高潜提升空间排序

| 优先级 | 模块 / 组件 | 当前饱和度状态 | 决定性代码 / 实测依据 | Gen6 核心处置方向 `[Hypothesis]` |
| :-: | :--- | :--- | :--- | :--- |
| **P0（Priority #1 最高红利）** | **原生 `20.8×22.8 μm` 硅像素前端与微顶点发现 (`ACORN` + `extract_tracklets_gpu` + `Billoir 150 μm 地板` + `Stream B` + `LCAG`)** | **严重自毁与离散截断瓶颈（`+24.4 pp` 空间）** | `F30 T@1% = 30.35%` 距 `E2-I` 上界 `54.77%` 差 **`24.4 pp`**；§4.3 实测 E5-0B 将原生 `20.8 μm` 劣化 **`16×–470×`** 并丢弃 **`20.6%–74.7%`** 真 $\tau$ 簇（`150 μm` 地板致盲 `86.7%` 1p-$\tau$，`Stream B` 混池 `9,748 μm`） | **升级为 Priority #1 全像素引擎 (`Engine 0`: `P0-PixA/B/C/D`)**：无截断 `R3` 全像素 + `EDmamba`/跨层 `SRD` 去暗噪 + `7×7 SmartPixStampNet` MDN 拆簇 + 连续 `4D-nD-RoPE` `PA-FlatFormer` + 射线剪切 `6×64×64` `Foveal-DeepCore` + 无地板能量自适应 `FP64 NDIVE-Billoir-v2` 与材料感知 `Triplet-Kink` 图（详见 [08_full_pixel_resolution_study.md](./08_full_pixel_resolution_study.md)） |
| **P0（最高红利）** | **跨模态融合 (`GatedResidualMultimodalFusion`)** | **严重欠表达** | 融合前将全 3D 探测器压缩为 `3×256d` 全局向量；完全无法实现径迹-簇射 / 径迹-缪子逐粒子对齐 | 升级为几何偏置的粒子/径迹-站-缪子局部 Cross-Attention + 能量守恒软关联（`Split-MCS-HGPF-UOT` + `IPT-Spec` 准直桥） |
| **P0（最高红利）** | **全量数据缩放与预训练 (`Dev-Train 1.75M` 未使用 + `Phase-0B` + `Pure-SSL r==14`)** | **强数据/表征未饱和** | 尚余 `1.75M` 非硅 bulk（`Kish N_eff` 可扩 `9.5×`）与 `252k` `Pure-SSL`；Phase-0B 仅全局 InfoNCE（~14 正例/批）且无无标签 SSL 能力 | 流式全量 `2.55M` 训练 + 混合 `MC + Pure-SSL (r==14)` 的粒子级/体积能量预测预训练（CoMM-JEPA + PoLAr-MAE + 细粒度衰变签名） |
| **P0（基础设施）** | **训练与数据工程栈 (`GradCapper` / 同步 / Loader / `torch.compile`)** | **严重 GPU 饥饿（`15.8%` VRAM）** | H100 MIG 仅 `245 evt/s`（`520 ms/step`）；7/8 步双 backward；>400 小 kernel；T4 模拟 `bf16` Bug | 全面实施 §2.2 加速路线，释放 **3.5×–6.0×** 算力红利 |
| **P1（高红利）** | **Stage-2 尾部头 & `INFERNO` & `FastMTT`** | **冻结饱和 / 功能半失效** | 800k 下 `Head B - Head A = +0.00 pp`；INFERNO 零形状误差 + 输出丢弃 + bin 塌缩 `1e-13`；FastMTT 单迹 + 双计数 + 对称高斯 $m_T$ | 废除冗余冻结 MLP 重拟合，改用 Lipschitz 约束低秩尾段半解冻（Tail-HydraLoRA）+ 真正接入形状误差的 Unbinned INFERNO + 修复多迹非对称 FastMTT |
| **P1（高红利）** | **量能器主干 (`SpConvNuGraph2` + `NOMAD` + `E2 Interm`)** | **存在明显功能 Bug 与伪影** | `e2_interm[:18]` 丢 5/6 中间块；`pmu_x=pmu_y≡0`；`GroupNorm` 空体素偏置；`f_late` 依赖 `dbbdb51` time-walk 伪影 | 修复 `E2` 切片与 `pmu_xy`、改为真稀疏/点云算子、去除 `dbbdb51` 时间捷径依赖、引入 `Front30 → ScintOnly` 特权蒸馏 |
| **P1（高红利）** | **异构架构家族集成 (`AttnReg` / `ZeroMHA`)** | **多样性完全未激活** | Phase-5 Blender 赋权均为 **`0.0%`**，4 种子 `E5-0B` 在 `r==15` 反超 13 模型集成 6/8 项指标 | 赋予全部候选家族同等预训练起跑线与独立种子，引入真异构强主干（如纵深双向 SSM / Hydra + 可控破缺几何等变 L-GATr） |
| **P1（需拆除 `150 μm` 地板）** | **`Billoir PV Fitter` + `Plane-Z Refiner`** | **被人工地板锁死（非真天花板）** | 旧 `Front30` 中位 XY `0.157 mm`（`r==15` `0.200 mm`）实为 `silicon_tracker.py:1265` 硬加 `150 μm` 正交方差地板所致（淹没 `86.7%` 1p-$\tau$ $d_0$），而理论 2 平面 IP 极限为 **`5.8–8.7 μm`** | 拆除 `150 μm` 地板，改用能量自适应分段 Highland 协方差 + 亚像素拆簇异方差 $\hat{\boldsymbol{\Sigma}}$ 驱动 `FP64 NDIVE-Billoir-v2`（PV + SV + 材料感知 1p-Kink 联合求解） |
| **P2（近饱和）** | **`RN-LA` 主训练损失 & `Bag5ResMLP` CARL 鞅引擎** | **成熟稳健（需收紧极尾）** | Theorem 3.1 无偏性经 `+5.41 pp`（$p=1.2\times 10^{-158}$）铁证；`Hermans SBC = 0.0117`、`Wilks KS p = 0.804`；仅 `r==15` `Gate 1/2` 极尾待收紧 | 保留为 Gen6 核心统计底座；对 `g_max_cap` 收紧至 `[4.5, 5.5]` 并加逐箱 `N_eff,bin` 护栏 |

---

## 4. Q4：关键物理信息损失链与八大泄漏/伪影攻击面全景

### 4.1 从原始探测器击中到最终得分的四级信息损失链 `[已实证事实 / Verified Fact]`

1. **第一级：前端提取与硬截断（不可逆源头损失）**
   - **缺失 `pix_parent_tid`**（`build_csr_cache_rdf.py:445-447`）：直接毁坏全量训练集 `LCAG` 谱系监督（所有 `(PV, weak)` 边错标为 `parent_daughter`，双粲不同母粒子交叉边错标为 `same_weak_parent`）。
   - **像素硬截断 `N_MAX_CLUSTERS = 4096` + loader `max_pix = 2048`**：在 `48a9e3d` `PixDark=1e-5`（`~8,200` 过阈暗簇）或高能深簇射中将直接驱逐真实次级顶点像素簇。
   - **有效通道浪费**：`spec_feat[:, 10:24]`（58.3%）与 `global_feat[:, 23:32]`（28.1%）永久填零；硅层物理覆盖仅占钨横截面 `28.19%`。
2. **第二级：中端离散重建与硬切片（高可挽回损失）**
   - **固定几何锥硬过滤**（`silicon_tracker.py:541-960`）：每层截 `64` 簇、`top_pairs_per_step = 72`、固定假设动量 `8 GeV` Highland 窗、`max_slope = 0.26 rad`、硬限 `96` 条径迹段，再由 `LCAG` 硬截 `top_k = 20` 条；`ACORN` 完全不参与构图，大角 1-prong $\tau$ 拐折与密集 3-prong 子径迹在前端即被永久丢弃。
   - **Stream B 局部破坏**（`unified_spconv_moe_pvsi.py:1148-1308`）：围绕粗糙 `v_anchor_mm`（未用精准 Billoir PV）仅取 $r \le 45\,\text{mm}$ 像素（丢弃大角径迹），并按 1D 键 `pl*4.0 + tx + 0.5*ty` 排序后硬做 `4:1` 池化，将不同硅层边界与二维远距点强行混池。
   - **关键功能截断与失效**：`expert_e2_interm` 切片 `st_h[:, :18, :]` 硬丢 5/6 中间硅段量能器响应；`spec_inbore_feat` 缺失令 NOMAD `pmu_x = pmu_y ≡ 0`；`FastMTT_4d` 单迹截断 + 双重计数 $p_T$ + 对称高斯惩罚 $m_T$；`SpConvNuGraph2` mask 前 `GroupNorm` 向 66.6%–98% 空网格渗入偏置。
3. **第三级：跨模态全局向量压缩（最大架构信息损失点）**
   - `GatedResidualMultimodalFusion`（`ec2_spconv_lca.py:603-715`）先将 54 站×40 条 3D 量能器、96 径迹 + 512 硅像素与磁谱仪分别压成 **3 个孤立 256d 全局向量 `(z_cal, z_si, z_spec)`**，彻底丧失粒子级空间对应关系：网络无法直接验证某条高 IP 硅径迹是否精准指向量能器前部 EM 核心（$\tau \to e / \pi^\pm\pi^0$）或是否与磁谱仪中的带电 $\mu$ 几何外推吻合（$\tau \to \mu$ vs $D \to \mu X$）。
4. **第四级：末端冻结优化瓶颈**
   - Stage-2 `StratumRoutedNPHeadV3` 锁死在冻结 `256d` 特征 + 强 Lipschitz（实测 `0.64–1.04`）上，无法引导骨干挖掘 0.1%–1% FPR 极尾正交特征（800k 增量为 `+0.00 pp`），且 `INFERNO` 既无形状误差也未接入推理得分。

### 4.2 Truth-Leakage、Masking-Leakage 与 Simulation-Artifact 八大攻击面审计

`Gate-A == 0.0`（`verify_gen5_truth_invariance`）**真实证实** `PinpointGen5UnifiedNet.forward()` 与推理 dataloader 均不读取任何真值列（且 `i.i.d. <= 6.7e-6`），但 `Gate-A` 无法捕获输入端**超物理精度泄漏、模拟器伪影捷径与审计建模失真**：

| # | 攻击面 | 核验状态 | 精确证据 (`file:line`) | Gen6 强制修复硬约束 |
| :-: | :--- | :---: | :--- | :--- |
| 1 | **磁谱仪无涂抹真值坐标** | **确认存在（严重）** | `FaserSD.cc:46`；`geometry_p0.py:99-100` (`0.58/0.017 mm` 0 引用)；`observables_frontend.py:461` 去重无代码 | 前端强制施加 `sigma_x=0.58 mm, sigma_y=0.017 mm` 涂抹 + `0.1 mm` 去重，并双轨量化真实落差。 |
| 2 | **`dbbdb51` Time-Walk 径迹多重性伪影** | **确认存在（严重）** | `dbbdb51:ScintSD.cc:281-288 (L284-286)`；`fast_rdf_extractor.hpp:994,1043`；`calorimeter_desat.py:691` (`f_late`) | 消融 `bar_time_ns` 对当前分数的真实贡献；面向 `48a9e3d` 重建无伪影时间特征。 |
| 3 | **`48a9e3d` 无条件双重饱和 Bug** | **确认存在（高危迁移 Bug）** | `48a9e3d:ScintSD.cc:369`；`fast_rdf_extractor.hpp:1027`；`observables_frontend.py:332` | 增加 MC provenance 版本开关，禁止对已饱和输入二次施加 `14400(1-e^{-N/14400})`。 |
| 4 | **`v_anchor_mm` / `o_route` / 全局计数** | **纯观测安全（含死零列）** | `run_phase1_e1_ladder.py:180-275`；`observable_router.py` | 确认零真值泄漏、零跨事例批泄漏；清理 `spec_feat[10:24]` 与 `global_feat[23:32]` 死列。 |
| 5 | **预计算径迹段与暗噪截断掩码** | **纯观测安全（存在暗噪溢流）** | `silicon_tracker.py:541-960`；`fast_rdf_extractor.hpp:1160-1188` | 严防 `48a9e3d` `PixDark=1e-5` 顶满 `4096` 截断上限，需在聚类/硬件零抑制前过滤单像素低电荷暗点。 |
| 6 | **Phase-0B “无味分类”宣称** | **确认存在隐蔽标签监督** | `phase0b_relational_pretrain.py:151-205` (`true_e_lep_gev`, `rel_flight_l3d`, `origin_head`, `y4==2`) | 明确定义为**仿真物理真值监督预训练**，不得混淆为可跑在无标签数据上的 Pure-SSL。 |
| 7 | **骨干 `sally_head` 退化 & `LCAG` 错标** | **确认存在代理退化/标签错配** | `unified_spconv_moe_pvsi.py:1586-1632`；`weak_decay_lcag.py:691-706` | 删除未用且退化的启发式 `sally_head`；在 CSR 提取中补写 `pix_parent_tid` 修复 `LCAG`。 |
| 8 | **`Stress400` 暗噪与 Birks 审计偏乐观** | **确认存在建模失真** | `systematics_stress_audit.py:103-112,231-265,394` | 重写全量 `16,489` 暗像素/事例 + `4096` 截断模拟器，并在真实 `48a9e3d` 步长级 Birks 样本上直测域迁移。 |

### 4.3 Native `20.8×22.8 μm` Pixel Resolution Destruction Audit（原生全像素分辨率摧毁实证审计）

针对 `Pinpoint_G4`（`dbbdb51` 与 `48a9e3d`）、`gen5` 硅全链路源码以及开放 `Dev-Train`（`2.55M` 全量索引 + `12,000` 例 `r=0..5` 原始 ROOT `Hits/pixelHits`）执行的专项深潜审计（完整定量推导、存储算力包络与 `G1–G7` 训练前逐行门禁详见 **[08_full_pixel_resolution_study.md](./08_full_pixel_resolution_study.md)**）揭露了以下决定性实证事实 **`[已实证事实 / Verified Fact]`**：

1. **像素节距主导物理体制（推翻“钨散射淹没像素精度”的旧认知）**：
   - 官方 `Pinpoint_G4` 在 `Hits/pixelHits` 中 **100% 无损落盘** 15 层 `12,788 × 8,596`（共 `16.49` 亿）非正方形 `20.8000 × 22.8000 μm`（`10.0 μm` 厚无磁场 `B = 0.0 T` ITS3 CMOS）原始像素。
   - 在 FASER Upgrade 的高能能谱下（`Front30_true` $\nu_\tau$ 中位 $E_\nu = 644.9\text{ GeV}$、$E_\tau = 315.5\text{ GeV}$、带电 $\tau$ 子体中位 **`E = 61.3 GeV`**），单层 `Front30` 模组（`2.967 X_0`, `30.010 mm`）的精确分段 Highland MCS 位移仅 **`7.3 μm`**（`100 GeV` 时仅 **`4.5 μm`**），在 $E > 21.5\text{ GeV}$ 时已小于 `20.8 μm` 节距（$E > 74.7\text{ GeV}$ 时小于 `6.00 μm` 单像素 RMS）——**超过 `75%` 的 $\tau$ 子体处于像素节距主导区**！
   - 理论 2 平面反推撞击参数精度达 **`8.7 μm`（`dbbdb51`） / `5.8 μm`（`48a9e3d` `3.0 μm` 扩散**，`53.33%` 单 MIP 跨 `n_pix >= 2` 使质心 X-RMS 由 `6.00 → 3.86 μm`），令中位 $d_0 = 24.7\,\mu\text{m}$ 的 1-prong $\tau$（`86.7% < 150 μm`）成为 **`3–10σ`** 强信号，令中位 `4.9 mrad` 的 1-prong Kink 成为 **`8.6σ`** 信号。
   - 3-prong $\tau$ 在衰变下游第 1 层活跃硅面的最近邻子体中位间距仅 **`54.6 μm`**（`33.3% < 25 μm`、`50.0% < 50 μm`、`66.7% < 150 μm`）；在 `35 μm` 间距下，8-连通合并率在 `dbbdb51` 达 **`54.1%`**、在 `48a9e3d` 达 **`84.4%`**（合并簇双峰率 `8.73%–10.68%` 比单迹 `0.18%` 高 `48×`）。
   - **重要物理边界（`10 μm` 薄硅零单层测角）**：前向 $\tau$ 子体（中位 `18.1 mrad`，P90 `73.5 mrad`）穿过 `10 μm` 无磁场硅的几何横向扫掠仅 `0.18–0.74 μm`（`< 0.035 px`），**单层 2D 簇形态不含入射角信号**，其真实物理价值集中在亚像素质心、近距合并多叉拆簇、`<20 μm` 同像素 `2× MIP` 重叠识别与 `PixDark` 暗噪剥离。

2. **E5-0B 将原生 `20.8 μm` 劣化 `16×–470×` 并丢弃 `20.6%–74.7%` 真 $\tau$ 簇的逐级实测台账**：

| E5-0B 破坏环节（精确源码位置） | 空间分辨率劣化 / 几何偏差 | 实测真 $\tau$ 簇截断损失率 (`Front30_true`) | 核心物理后果 |
| :--- | :--- | :--- | :--- |
| **节距公式 Bug** (`geometry_p0.py:455-456`) | `det_w/nx` 导致边缘线性漂移 **`+9.60 / +11.20 μm`** | `0%`（坐标偏移） | 破坏 `+X/+Y` 边缘跨平面亚像素外推 |
| **提取器形态丢弃与 `4096` 截断** (`fast_rdf_extractor.hpp:327-465,1142-1236`) | 丢弃全部 2D 像素邮票、`(dc_box, dr_box, cov, emax_frac, n_peaks)` 与 `pix_parent_tid` | 清洁 `4.66%`；**`48a9e3d PixDark=1e-5` 下暴增至 `40.30%`**（`84.8%` 事例受损） | 合并多叉簇（`54.1%–84.4%`）不可逆坍缩为 1 点 |
| **Loader 静默腰斩** (`rn_la_and_stage2.py:1144`, `fast_csr_loader.py:400,527`) | 切 `[:2048]` 致 `Plane 4..14`（含全部 `Interm150` & `IPT`）失明（`∞`） | 清洁 **`20.57%`**（`p0..5` 丢 `24.30%`）；**`PixDark=1e-5` 下 `p0..5` 丢 `76.29%`！** | 直接砍断长寿命 $\tau$/charm 下游基线与无散射 `IPT` |
| **FISTA EM 粗栅格** (`silicon_tracker.py:304-534`) | **`2,000 μm`** 粗网格（**`96×`** 劣化）；锚点 `800 μm` KDE | `0%`（空间压制） | 紧致 `54.6 μm` 3-prong $\tau$ 核心误判为 EM 并被剥离 |
| **ACORN (`384`) & `extract_tracklets_gpu`** (`ec2_spconv_lca.py:462`, `silicon_tracker.py:738-745`) | 写死 `p = 8 GeV` $\to$ **`388 μm` 匹配窗（`19×` 劣化）** + `36.6 μm` 假初方差 | ACORN 丢 **`74.70%`**；Tracklets (`64`/面) 丢 **`74.21%`**（**`78.70%`** 事例受损） | 密集核心内每窗 `min` 单选混淆分叉，丢弃大部子迹 |
| **`DifferentiablePVSVFitter` 硬方差地板** (`silicon_tracker.py:1265-1266`) | 硬加 `+0.0225 mm²` = **`150 μm` 正交方差地板（`17×–26×` 劣化）** | `96 → 20` 径迹进 LCAG | **直接致盲 `86.7%` 的 1-prong $\tau$（真 $d_0 < 150\,\mu\text{m}$）** |
| **Stream B 1D 排序 `4:1` 混池** (`unified_spconv_moe_pvsi.py:1214-1270`) | 4-hit 池化组中位 XY 跨度 **`9,748 μm`（`469×` 劣化！）**，`4.48%` 跨层混池 | 丢弃 **`67.31%`**（**`90.0%`** $\nu_\tau$ 事例受损） | 名为“RawPixel”实为厘米级模糊，彻底摧毁微顶点拓扑 |

> **关键工程结论 `[已实证事实 / Verified Fact]`**：经暗噪安全过滤后，全量 `2.55M` `Dev-Train` 无截断全像素 `R3` 表示仅占 **`16.41–24.57 GB`（obs-only；含真值 `21.96–30.12 GB`**；其中活性硅 `Front30+Interm150` 仅 `2.30–3.44 GB` obs-only / `3.07–4.22 GB` 含真值），硅主干显存 `< 2.0 GB`、仅 `~5.8 GFLOPs/活性事例`。因此，**全面释放原生 `20.8 × 22.8 μm` 全像素分辨率（`Engine 0`: `P0-PixA/B/C/D`）成为 Pinpoint-Gen6 攻克 `24.4 pp` `Front30` 缺口的第一优先级研究方向**，且任何正式训练前均须强制通过 [08_full_pixel_resolution_study.md](./08_full_pixel_resolution_study.md) 确立的 **7 项训练前逐行代码审计门禁（`G1–G7`）**。

---

## 5. Q5：历史实验失败源码根因取证与 Gen6 复活路线图

### 5.1 Stage 97 / S4（`MAE3`、`EMA3` 与等算力对照） `[已实证事实 / Verified Fact]`

审计对象：`src/analysis/flavour/s4/{models,dataset,compute_profile}.py`、`roadmap/results/s4_empty_matched_budgets.json`、Stage 97 / 163 / 181 / 182 报告（旧版 `MC 10081–10084`，`100k` 语料，`Val=10k`——`0.1% FPR` 仅含 7 个背景事例，统计噪声大；轻主干 `dim=96`, `64 global_tokens`；实测矩阵算力 `1.8043e15 ops`）。`s4/dataset.py:14-182` 证实 `MAE3`（`mask_ratio=0.75`）无坐标泄漏捷径：

| 方案（S4 旧 `MC 10081–84`） | `1k` Macro AP / NLL | `10k` Macro AP | `100k` Macro AP | `100k` `Tau@1%` / `0.1%` | 审计裁决 |
| :--- | :--- | :--- | :--- | :--- | :--- |
| `Scratch`（基线） | 基准 | 基准 | 基准 | `~3.56%` / `~0.56%` | `100k` 已触及 `dim=96` 小模型容量上限 |
| `MAE3`（3 ep 占用重建） | **`+0.0330`** / **`-0.0557`** | **`+0.0259`** | `+0.0053`（共支撑 `+0.0035`, CI95 跨零） | **零确认增益** | 少样本正则有效；满样本与低 FPR 尾区增益归零 |
| `EMA3`（全局池化自蒸馏 + VICReg） | 较 MAE3 `-0.028` | 较 MAE3 `-0.028` | 较 MAE3 `-0.011` | 劣于 MAE3 | 全局 `mean+amax` 池化蒸馏彻底销毁多目标局域拓扑 |
| `Matched-Compute Sup` | **严重过拟合**（NLL `1.535→6.432`） | 过拟合（`1.278→1.305`） | `+0.000157`（零收益） | 无增益 | 证实 `MAE3` 低标注优势非单纯多步训练所致 |

### 5.2 深度源码取证：为何 Stage 328 & 329 的 SSL/JEPA 改善（或看似改善）BA4/NLL 却在低 FPR $\tau$ 尾区失败？

**核心审计裁决 `[已实证事实 / Verified Fact]`**：Stage 328 与 Stage 329 **绝非“SSL 原理在低 FPR 失效”的证据**，而是两类截然不同的源码实现错配与后置课程灾难。

#### (A) Stage 328 `PinpointSSL-JEPA` 五重源码根因（`src/analysis/flavour/nextgen/pinpoint_ssl_jepa.py`）

首先纠正一项报告-源码不符：Stage 328 报告（`L39, L250`）误称 `PinpointSSL-JEPA` 未嵌入显式 3-hit `TrackletOps`，而实查 `pinpoint_ssl_jepa.py:1164-1238` 确有完整调用 `extract_soft_tracklets_batch`、`pairwise_skew_dca_features` 与 `DifferentiableStudentTVertexLayer`。其 `ssl300k_jepa_ft_100pct` 在 `Tune6k` 上 `1% FPR` 仅 **`5.67%`**（逊于同预算 `sup_scratch_20p` `6.17%`，且并入 3-Way 集成使 `BA4 58.76%→59.57%`、`NLL 0.9373→0.9275`，却将 `All 1% FPR` 从 `7.83%` 稀释至 `7.16%`、`D1` 从 `11.86%→9.62%`）的真正五重源码根因如下：

1. **J1（`~2.0M` 微顶点与径迹关系分支零预训练 + 旁路谱仪互锁）**：`forward_ssl_student`（`L1094-1155, L707-717, L764-768`）仅运行 `self.backbone`（`~5.7M`），整套 Level-4 软径迹段 + `d_DCA` + Student-$t$ Billoir 顶点分支在 SSL 期梯度恒零、微调期 100% 随机初始化；且 `ssl_mode=True` 跳过 `cobs_query` 并将 `compute_ipt_spectrometer_interlock` 置零。
2. **J2（Task 1b 空间 GMM 分辨率硬锁死在 `675 μm`）**：`L1464, L1477` 将归一化空间方差硬截断为 `sig_xy >= 0.005`（在 `135 mm` 尺度下即 **`σ_min = 675 μm`**，比 `20.8 μm` 像素粗 **`32×`**，远超 `50–300 μm` $\tau$ 冲击参数），只保留宽簇射包络（利好宏观 `BA4/NLL`），彻底抹平微米次级顶点信号。
3. **J3（预训练语料 `71.5% D2_obs` 严重域偏）**：`l2_ssl_300k` 中 `239,370 / 334,754`（`71.5%`）为无硅覆盖的 `D2_obs`，稀释硅表征容量。
4. **J4（LLRD 饿死底层传感器 + 错配基线制造“NLL 改善”幻觉）**：微调以 `lr=6e-4` 叠加 LLRD $\xi=0.78$（`L1016-1041`），把 Level-0 编码器学习率压至 `2.22e-4`（仅 `sup_scratch_20p` 的 `27.8%`），无法在 20 passes 内对齐随机初始化的微顶点头。相对正确基线 `sup_scratch_20p`，`ssl300k_jepa_ft_100pct` **实为全指标退化**（`BA4 58.04% vs 58.50%`, `NLL 0.9729 vs 0.9582`, `1% FPR 5.67% vs 6.17%`）；报告所称 `ΔNLL = -0.0056` 仅来自对比严重过拟合（`262` passes）且改动了 `drop_path/wd/bs` 的 `sup_scratch_equal_compute`。
5. **J5（微调缺 `GN2` 鬼影门控与尾区排序损失）**：`L1650-1711` 未压制钨靶 `97%` 假位移鬼影，导致 JEPA 在高分尾区引入高方差打分，并入集成反而拉低 `1% FPR`。

#### (B) Stage 329 `PinpointSSL-v2` + `Gen4_SSL_Tail` 尾区崩塌（`6.40% → 1.53%`, `0.1% → 0.00%`）逐行取证

控制变量实测（`stage1_summary.json`、`stage330_forensics_summary.json`）给出决定性铁证：无四阶段课程的 `gen4_full` 为 `2.92%`（`Tune6k` 集成 `6.40%`）；**零 SSL 但挂载四阶段课程的 `scratch_100pct` 暴跌至 `0.83%`**，而挂载相同课程的 `ssl_v2_ft_100pct` 反为 **`1.00%`（`+0.17 pp`）**。摧毁尾区的真实元凶是四重代码缺陷（外加 SSL-v2 欠训练）：

1. **首要元凶——在位 `NC + 极化 τ→μ` 合成手术（`run_gen4_ssl_and_tail.py:575-716, 761-762`）**：以 `surgery_frac=0.08` 注入 `2,560` 例合成 `tau→mu`（样本暴增 **`+182%`**），诱发“中等能量 + 孤立软 $\mu$ = `tau_mu`”伪捷径，导致真实低能高 $y$ `numu_CC` 在 `logits13[:, 1]` 上飙升至 `+1.564`，背景右尾最大值（`+2.013`）倒挂超过信号最大值（`+1.004`）。**免重训仅将 `logits13[:, 1]` 归零，`Tau@1%` 立即反弹 `4.92×`（`0.80% → 3.93%`），`Tau@0.1%` 反弹 `8.0×`（`0.07% → 0.53%`）！**
2. **Stage-3 无 HT 权重硬负过采样 + 过度解冻（`run_gen4_ssl_and_tail.py:883-949`, `upart13_tpauc.py:507-551, 578-642`）**：每 `bs=128` 强塞 `32` 例硬负 + `16` 例边界 $\tau$ 却在 `l_nll` 中完全缺失 Horvitz-Thompson 权重，同时解冻 `68.3%`（`4.33M`）主干参数配极弱 KL（`0.20`），彻底扭曲后验似然比。
3. **`tanh` 饱和与正交损失互搏（`upart13_tpauc.py:78-83, 150-156, 665, 757-765`）**：硬编码 `-4.423` 先验平移把 `1% FPR` 推至 `-5.495` 后叠加 `6.0*tanh(s/6.0)` 令梯度减半（$\operatorname{sech}^2 = 0.47$），同时 `Quantile-Pivot` 惩罚背景打分与 $\log E_{\text{vis}}$ 相关性，与硬编码 `+0.22 * log(E_vis/400)` 直接正交打架。
4. **`LORT` + `lambda_mag` 压扁尾区动态范围（`L401-415`）**：将背景打分标准差压缩 **`2.37×`**（`0.621` vs `1.473`），牺牲极尾分离度换取表面校准 NLL。
5. **SSL-v2 严重欠训练与接口断连（`kubeflow_ssl_v2.log`, `ssl_sonata_v2.py:46,249-298,516,541-548`）**：仅跑 **3/12 epochs**（验证损失仍在陡降 `2.865→2.536→2.268`）、语料 `84.9% D2`、`±60 μm` 抖动、未导出 `persist_gate`，且 Stage-II 硬编码 `--passes-stage1 7` 欠拟合。

> **为何 Gen5 `Phase-0B` 打破了低 FPR 魔咒？** 相比 Stage 328/329，`Phase-0B` (1) 联合预训练全主干含硅径迹/`ACORN`/`LCAG`/PV/SV；(2) 保持原生 `20.8 μm` 空间精度；(3) 使用强物理真值监督；(4) 下游配严格无偏 `800k RN-LA` 而非合成手术/无权重硬负过采样，最终推动单种子均值跃升至 `20.53%`（`r==15` 集成 `21.41% / 9.05%`）。

### 5.3 历史失败全景归因与 Gen6 复活决策矩阵

| 历史失败项（阶段） | 失败表现 | 归因分类 | Gen6 复活裁决与前置条件 |
| :--- | :--- | :--- | :--- |
| **Stage 328 `PinpointSSL-JEPA`** | `1% FPR` `5.67%` < scratch `6.17%` | 源码未预训练微顶点分支 + `675 μm` 下限 + LLRD 饿死 + D2 域偏 | **高优先级复活**：在 `Pure-SSL (r==14, 252k)` 上以**原生 `20 μm` 跨硅层轨迹预测 + 粒子级跨模态 `Si↔Cal↔Spec` JEPA** 联合预训练全主干，与 Phase-0B 同算力对照 |
| **Gen5 `EC-5` 直接端到端 NSBI** (S333) | 全局 `NLL=1.09` 差，但 **`F30 T@1% s42 = 12.99%`（80k 全场最高！）** | 小 `bs=64` 高方差比值损失伤全局 NLL，却在硅区高信噪比处展现极强潜力 | **高优先级局部复活**：以“RN-LA 主干 + 硅区专用过程似然比头”形式复测 `Front30` 收益 |
| **Gen5 `AttnReg` / `ZeroMHA`** (S336) | 落后 `E5-0B` `~3–4 pp`，集成权重 **`0.0%`** | **不公平预训练起跑线**（零 Phase-0B 预训练）+ `BirksDR` 拖累标称精度 | **高优先级复活**：赋予所有候选异构架构（如 `Longitudinal-Hydra` / `PTv3` / `L-GATr`）同等 Phase-0C 预训练起跑线 |
| **Stage 329 `PinpointSSL-v2` (Sonata)** | 仅跑 3 ep，下游被四阶段手术摧毁 | 严重欠训练（3/12 ep）+ `84.9% D2` + 下游课程灾难（比同课程 scratch 高 `+0.17 pp`） | **中优先级复活**：彻底剥离四阶段手术，均衡硅区采样并训练至收敛 |
| **S4 `MAE3` 粗占用掩码重建** (S97/181) | `100k` 满样本增益归零，低 FPR 无效 | `dim=96` 小模型 + 粗占用目标不含能量/径迹物理 | **部分复活**：升级为高分辨体积能量/轨迹连续性填充（如 PoLAr-MAE）作混合预训练分支 |
| **Gen5 Stage-2 `StratumRoutedNPHeadV3`** (S334–337) | `Full T@1%` 零增益/微负（`r==15`: `21.406%` vs `Head-A 21.411%`） | 上游 RN-LA `Head-A` 已近贝叶斯充分统计量；冻结 256d + `L<=2` 饱和 | **改造或精简**：要么引入低秩尾段半解冻（Tail-HydraLoRA），若在 `Gen6-Val-Dev` 上配对 McNemar $p \ge 0.01$ 则果断裁剪 |
| **Gen5 `EC-3` 全事件对象凝聚 / `EC-4` 隐变量 SBI** (S333) | `EC-3`: `6.72%`, `PV XY 0.55 mm`；`EC-4`: `4.73%`, `ESS=12.7` | 1D 闪烁体千粒子混叠无清晰边界；高维潜变量后验坍缩 | **不以全事件复活**（`EC-3` 仅限硅区局部顶点软聚类；`EC-4` 仅保留 SBC 诊断） |
| **S4 `EMA3`、S325 `MV16`/`1 mm` 投影、S329 `NC+τ→μ` 合成手术与无权重硬负过采样** | 系统性破坏微米拓扑或导致尾区倒挂崩塌 | 真实方法论硬伤 / 物理失真 / 统计学违约 | **永久禁止** |

---

## 6. Q6：Gen5 声称的因果与统计有效性审计、全量数据账本与 Gen6 治理蓝图

### 6.1 三栏认识论清算：已实证事实 vs 混杂/未验证声明 vs 研究假设

| 类别 | 核心论断与精确量化依据 |
| :--- | :--- |
| **A. 已实证事实 `[Verified Fact]`** | 1. **`RN-LA` 定理压倒性优于标量 HT 与无权重**：`400k` 同池 `E4-E (14.77%)` 碾压 `E4-C scalar_ht (9.25%)`（`+5.41 pp`, McNemar $p=1.21\times 10^{-158}$）与 `E4-D unwt (3.68%)`（`+10.59 pp`, $p=0$），彻底消除 `43.7×` 权重方差崩溃。<br>2. **`200k → 400k → 800k` 纯净缩放真实强劲**：同架构同 `RN-LA` 下 `Full T@1%`: `10.42% → 14.17% → 18.11%`（每翻倍约 `+3.8 pp`），`Kish N_eff` 由 `67k → 76.5k → 267.3k`。<br>3. **`E5-0B` 均值跃升真实（但方差压缩口径有误）**：独立 `800k` 预训练种子 `s45` 复现 `20.52%`（`s42..44` 为 `20.43%/20.60%/20.55%`），较 `800k` 无预训练均值 `18.11%` 净增 `+2.42 pp`（`s42` vs `E4-G s42` 配对 McNemar $p=3.04\times 10^{-19}$）。<br>4. **`r == 15` 单次盲测零退化验证**：预注册 21 项通过 `19/21`，`Full T@1% = 21.41%`（vs `Dev-Val 21.53%`, `-0.12 pp` 在 1σ `±0.27 pp` 内）、`F30 T@1% = 30.35%`、`9/9` PV Pulls、`4/4` Tong NP 切点全过、2t 物理显著度 **`Z0_sys,2t = 1.0986σ`**（4-分箱 `3.959×`）、`Wilks KS p = 0.8044`、`Hermans SBC max_err = 0.0117`。<br>5. **新实测 Pass-1 样本内硬负压低偏置**：对齐 `pass1_dev_train_scores.parquet`（`2,459,739` 例）与 `train80k_ht_csr.npz`（重叠 `43,642` 例非硅）发现，`ScintOnly` 背景 `Top-5%` 样本内入选率 **`4.402%` vs 样本外 `5.009%`（`-12.1%`）**，`InBore` 背景 **`4.567%` vs `5.005%`（`-8.8%`）**（因 `train80k` 仅占非硅池 `1.41%`，对 Gen5 全局扰动仅 `~0.17%`，但若 Gen6 用 `400k/800k` 挖掘将放大至 `31%` 重叠）。 |
| **B. 混杂或未验证声明 `[Confounded / Unverified]`** | 1. **“E5-0B 四种子方差压缩 `10×`（`20.53 ± 0.07%`）”**：**严重混杂**。`s42/s43/s44` 复用同一颗 Phase-4 `400k` 6-ep 主干（MI100 FP16），仅 `s45` 独立跑了 `800k` 4-ep（H100 BF16），实际仅 **`n = 2` 次独立预训练初始化**，直接导致 `WhitenedQuadraticNSBIEngine` 的 `2` 个 SVD 认识论模态（`nsbi_atlas.py:486` `k_keep=min(2, m_seeds-1)`）与 `Gate 4` 方差被系统性低估。<br>2. **“Phase-0B 相比从头训练净增 `+2.42 pp`”**：**缺失等算力对照**。`E5-0B` 消耗 `8.8M–9.6M` 总曝光，而 `E5-Unified-SWA` 仅 `6.4M`（`8 ep`），缺失 `12–14 ep` 从头训练对照；且 `Phase-0B` 实为强物理真值监督预训练而非无标签 SSL。<br>3. **“`80k → 200k` 缩放与 NLL `-0.218` 暴降”**：**三重混杂**。`E4-A (80k)` 用均衡先验 `bal_ht`（`16 ep=1.28M`）而 `E4-B (200k)` 同时切换自然 MC 先验 + `RN-LA` + 硬负挖掘（`12 ep=2.40M`），缺失 `80k RN-LA` 对照，`-0.269 nats` 来自先验熵变化（`1.386 → 1.117`）。<br>4. **“13 模型 4 家族异构集成优越性”**：**已证伪**。`AttnReg` 与 `ZeroMHA` 权重严格为 **`0.0%`**（白耗 `~76.5 GPU-h`），实为 9 个同构 `Unified`；且在 `r == 15` 上单独 4 种子 `E5-0B` 在 **6/8 核心指标反超 13 模型集成**（`Full T@0.1%: 9.35% vs 9.05%`, `F30 T@0.1%: 16.09% vs 15.59%`, `BA4: 57.79% vs 57.67%`, `Z0_sys,2t: 1.1019σ vs 1.0986σ`）。<br>5. **“SWA 独立增益”与“`E2-A..H` 跨种子方差”**：`E5-Uni-SWA` (`18.11 ± 0.68%`, `n=3`) 与 `E4-G` (`17.98%`, `n=2`) 高度重叠且无同种子配对对照；Stage 332 `E2` 继承了 `e1_e_s42 (3.67%)` vs `s43 (4.85%)` 的 `1.18 pp` 种子偏置；Stage 333 `E2-G → EC-1` 捆绑了 `D3+D4+D5+16ep` 且 `EC-1..6` 算力/batch 不等。<br>6. **NSBI `Gate 1 / Gate 2 / Gate 4` 闭合**：`Dev-Val` 冻结前原仅过 `3/5` 原始门（`Gate 4 2t CV = 5.80% > 5.0%`, `raw Gate 2 = 2.504`）；`Gate 2` 修正因子 `1 + N_val/N_cal ≈ 2.0` 对仅 ~28 参数的平滑样条校准器过于宽松，且即便除 `2.0` 后 `r == 15` 仍 **`Gate 2_adj = 1.727 > 1.30`**（`raw = 3.448`，`eCC_light` 14 例 `g > 5.0` 事例致 `E[e^g] = 1.183`），同时 `Gate 1`（`eCC_charm` 斜率误 `0.0623 > 0.050`）亦未通过。 |
| **C. 研究假设 `[Hypothesis]`** | 1. 放开全量 `2.55M` `Dev-Train`（消除 `1.75M` 休眠 bulk）+ 修复 §1.3 功能 Bug + 升级 `20M–40M` 细粒度跨模态骨干，可将 `Full T@1%` 推进至 `24–27%`、`F30 T@1%` 推进至 `35–42%`、`Z0_sys,2t` 推进至 `1.4–1.6σ`。<br>2. 在 `Pure-SSL (r==14)` 上复活原生 `20 μm` 跨层/跨模态 JEPA + PoLAr-MAE 可提升对 `48a9e3d` 真实 Birks/扩散域偏移的泛化稳健性。<br>3. 工程提速 §2.2 可实现 `3.5×–6.0×` 训练加速，支撑全部等算力对照与 `M >= 4` 完全独立端到端种子。 |

### 6.2 全量数据盘点、退役样本档案与 Gen5 核心指标/算力总账

#### (A) 历史与现役 MC 样本全清点（`/eos/project-f/fasersim-bonn/public/pinpoint/data`）

| Run ID 区间 | 文件数 | 状态 | 退役 / 留用依据 |
| :--- | ---: | :--- | :--- |
| `10035–10059` / `10060–10067` / `10077–10080` | 早期试产 + `2,579` + `4,565` | **已退役** | 旧版几何与过渡预生产批，与 96 面板 + 15 层硅几何不兼容 |
| `10081, [10082移出], 10083, 10084` | 现存 `3,082`（原 `7,240`） | **已退役（S314 废止）** | 源映射断裂、12 块背钨板 Z 错位致 `10.96%` 空气顶点、$\nu_\tau$ 2.312 TeV 截断、NC 0% Charm、零 Birks/饱和 |
| 自产 `v6_clean_v3`（S318/324） | `60k` + `4.8k` syst | **仅作跨域探针** | 已修 Birks/SiPM/几何，但仅 `32k` 均衡训练（比主库小 `80×`）；`shards/100..149` 永久封存 |
| **官方 Bonn `MC 10085–10088` (`dbbdb51`)** | **`5,069` 文件（`~5.069M`）** | **现役唯一主基准** | `10085` $\nu_e$ `572` / `10086` $\nu_\mu$ `2,929` / `10087` $\nu_\tau$ `458` / `10088` NC `1,110`；含 §1.4 所列 `dbbdb51` 瑕疵，须与 `48a9e3d` 差异解耦 |

#### (B) `MC 10085–10088` 全分区精确事例账本与 Gen6 数据治理重构蓝图

> 注：`r <= 14` 由非封存索引 Parquet（Polars）实测；`r == 15` 仅摘自 `cache_manifest.json`；`r >= 16` 仅由 `.root` 文件名计数，零读取。

| 分区名称 | `chunk_id % 20` | 文件数 | 净事例数 | `Front30` / `Interm150` / `ScintOnly` / `InBore` | $\nu_\tau$ (`e/μ/had`) & Charm | 历史触碰与 **Gen6 唯一合法用途** |
| :--- | :---: | ---: | ---: | :--- | :--- | :--- |
| **`Gen6-Train`**（原 `Dev-Train`） | `0..9` | `2,549` | `2,547,939` (`F30: 86,112`) | `86,112` / `2,088` / `1,929,350` / `530,568` | `229,986` (`117.6k/22.6k/89.8k`) · Charm `198,599` | 仅用了 `800k (31.4%)`；**Gen6 内部按 `r` 切 `K=5` 折**（`{0,1}..{8,9}`）执行全量 `2.55M` 流式训练或严格 OOF 挖掘 |
| **`Gen6-Screen`** | `10` | `253` | `252,980` | `8,539` / `213` / `191,274` / `52,974` | `22,999` (`11.9k/2.2k/8.9k`) · Charm `19,520` | 开放：早停、CARL/EB Pull 校准、Tong 切点、集成权重锁定（严禁反传） |
| **`Gen6-Val-Dev`** | `11` | `253` | `252,653` | `8,540` / `213` / `191,192` / `52,722` | `22,998` (`11.8k/2.2k/9.0k`) · Charm `19,875` | 开放日常消融与记分卡对比（注记：已承接 Stage 331–337 七阶段选型） |
| **`Gen6-Holdout-Int`（新增内部盲测）** | **`12`（剔旧 `2k` `TuneScreen`）** | `252` | **`250,000`**（`F30≈8.4k`, $\nu_\tau\approx 22.5\text{k}$） | `Legacy-Reg r=12..13` 合计：`16,907` / `428` / `380,781` / `105,884` | `r=12..13` 合计：`45,998` · Charm `39,480` | **Gen5 零接触新资产**：`0o444` 只读封存，**替代已消费的 `r==15`** 作为 Gen6 冻结后唯一一次内部独立盲测 |
| **`Gen6-Reserve-Holdout`** | **`13`（剔旧 `6k` `Tune6k`）** | `252` | **`246,000`**（+`6k` 回归锚） | 同上 | 同上 | 保留 `6k` 作 Stage 329 回归锚；其余 `246k` 默认休眠封存留作 Gen7 备用盲测 |
| **`Gen6-Pure-SSL`** | `14` | `252` | `251,978` | `8,420` / `210` / `191,022` / `52,348` | **物理零真值（`0` 真值列）** | Gen5 零接触；专供无标签 Pure-SSL / JEPA / Sonata-v3 与无监督域适应 |
| **`RETIRED r == 15`** | `15` | `252` | `252,000` | `8,555` / `213` / `190,672` / `52,560` | `22,998` · Charm `19,578` | **已在 Stage 337 单次解封并永久退役**（且 S329 `data_cache.py:205-209` 曾无标签用于 SSL）；严禁作 Gen6 选型或新盲测 |
| **`SEALED Cal-A / Cut-B`** | `16..19` | `1,006` | `~1,006,000`（未测量） | **未测量（永久封存）** | **未测量（永久封存）** | **最高级别永久封存**，仅留待论文/TDR 终版书面授权按 `Cal-A → Cut-B` 单次解封 |

#### (C) Gen5 全阶段关键指标、参数与算力总账（`Dev-Val` 统一口径 + `r == 15` 盲测）

> 注：除 S4（`1.8043e15 ops`）外，Gen5 各阶段 JSON **未测量**精确 FLOPs，下表显式标为 `未测量`。

| 阶段 / 模型族（种子） | 训练池 / 权重法 / 曝光 | 参数量 | 单种子 GPU-h | FLOPs | `Full T@1%` / `0.1%` [%] | `Full BA4` / `NLL` | `F30 T@1%` / `0.1%` [%] | `F30 W184` | `PV XY` [mm] | `2t Z0_sys` (`MC Z0`) |
| :--- | :--- | ---: | ---: | :---: | :---: | :---: | :---: | ---: | ---: | :---: |
| P1 `E1-E` (`n=2`, 去饱和) | `80k` / `bal_ht` / `1.44M` | `~2.5M` | — | 未测量 | `4.26±0.59` / `0.57` | `53.52%` / `1.0418` | `4.07` / — | `0.6966` | — | — |
| P1 `E2-G` (`n=2`, 全硅) | `80k` / `bal_ht` / `0.80M` | `~4.2M` | — | 未测量 | `4.23` / `0.86` | `54.53%` / `1.0289` | `4.30` / `0.86` | `0.7684` | `0.293` | — |
| P1 **`E2-I` (Oracle)** (`n=1`) | `80k` + 硅真值起源 | — | — | 未测量 | — | — | **`54.77` / `24.73`** | `0.8211` | `0.403` | — |
| P2 `EC-2` / `EC-6` (`n=2`) | `80k` / `bal_ht` / `1.28M` | `5.74M` / `7.01M` | `3.55h` / `1.95h` | 未测量 | `7.69` / `7.60` (`T@1%`) | `56.77%` / `56.50%` | `8.46` / `8.77` (`T@1%`) | `0.781` / `0.777` | `0.209` / `0.229` | `—` (`37.7`/`39.5`) |
| P3 `E4-A` (`n=2`, `80k`) | `80k` / `bal_ht` / `1.28M` | `7.78M` | `4.43h` | 未测量 | `7.82±0.22` / `1.95` | `56.76%` / `0.9795` | `9.23` / `2.43` | `0.7904` | `0.220` | `—` (`39.8`) |
| P3 `E4-B` (`n=2`, `200k`) | `200k` / `RN-LA` / `2.40M` | `7.78M` | `7.21h` | 未测量 | `10.42±0.23` / `3.23` | `51.37%` / `0.7614` | `17.45` / `5.79` | `0.8301` | `0.193` | `—` (`47.9`) |
| P3 `E4-C` / `E4-D` (`n=1`) | `400k` / `scal_ht` / `unwt` | `7.78M` | `7.39h` / `3.80h` | 未测量 | `9.25` / `3.68` (`T@1%`) | `0.765` / `1.066` (NLL) | `13.46` / `18.31` (`T@1%`) | `0.830` / `0.840` | `0.205` / `0.197` | `—` (`29.9`/`18.1`) |
| P3/4 `E4-E` (`n=5`, `400k`) | `400k` / `RN-LA` / `4.00M` | `7.78M` | `12.33h` | 未测量 | `14.17±0.92` / `4.83` | `53.41%` / `0.7276` | `20.19` / `7.60` | `0.8416` | `0.202` | `0.517σ` (`45.7`, ens) |
| P4/5 `E4-G` (`n=2`) / `Uni-SWA` (`n=3`) | `800k` / `RN-LA` / `6.40M` | `7.78M` | `7.03h` / `17.16h` | 未测量 | `17.98` / `18.11` (`T@1%`) | `55.68%` / `56.00%` | `24.57` / `24.00` (`T@1%`) | `0.851` / `0.844` | `0.212` / `0.213` | `—` (`81.0`/`83.2`) |
| P5 `AttnReg` / `ZeroMHA` (`n=2`) | `800k` / `RN-LA+SWA` / `6.40M` | `8.00M` / `8.11M` | `19.45h` / `18.78h` | 未测量 | `16.86` / `17.06` (`T@1%`) | `55.26%` / `55.78%` | `23.55` / `23.94` (`T@1%`) | `0.848` / `0.844` | `0.222` / `0.221` | `—` (`77.5`/`79.7`) |
| P5 **`E5-0B-800k`** (`n=4`†) | `800k` / `Ph0B+RN-LA` / `8.8–9.6M` | `7.78M` | `12.45h` | 未测量 | **`20.53±0.07`† / `8.59`** | **`57.70%` / `0.6620`** | **`28.21` / `13.54`** | **`0.8646`** | **`0.196`** | `1.091σ` (`76.9`) |
| P5 冻结集成 (`Dev-Val`) | 13 模型（9 激活同构） | `~70M` 激活 | 总 `~195h` | 未测量 | **`21.53` / `9.14`** | **`57.87%` / `0.6540`** | **`29.58` / `13.15`** | **`0.8694`** | **`0.188`** | **`1.0766σ`** (`75.67`) |
| **S337 盲测 (`r == 15`)** | 冻结集成（零改动） | 同上 | `<0.5h` 推理 | 未测量 | **`21.41` / `9.05`** | `57.67%` / `0.6537` | **`30.35` / `15.59`** | `0.8601` | `0.200` | **`1.0986σ`** (`75.07`) |
| — 其中 `E5-0B` 单独 (`r==15`) | 仅 4 种子 `E5-0B` | `31.1M` | `~50h` + 预训练 | 未测量 | `21.33` / **`9.35`** | **`57.79%` / `0.6534`** | **`30.51` / `16.09`** | `0.8591` | — | **`1.1019σ`** (`76.53`) |

*†注：`E5-0B` `s42/43/44` 共享同一 `400k` 预训练主干，`±0.07%` 仅反映微调期随机性，不代表全链路独立初始化方差。*

### 6.3 Gen6 六项强制反泄漏与统计有效性执行规程

1. **升级 `Gen6SealAuditGuard` 运行时钩子**：默认阻断集扩展为 `{r >= 16, r == 15, r == 12 (非 legacy_tune_screen), r == 13 (非 legacy_tune6k), sealed_truth_meta/, shards/100..149}`；仅凭带 SHA-256 冻结清单校验的 `--authorize-gen6-holdout-r12` 标志方可单次读取 `Gen6-Holdout-Int (r == 12)`，并全程维持 `Gate-A (atol=0.0)` 与 `i.i.d. (<= 1e-5)` 硬门禁。
2. **强制 $K=5$ 折 Out-of-Fold 硬负挖掘或全量 `2.55M` 流式训练**：彻底根除 `-12.1%` 样本内硬负压低偏置；优先采用流式全量 `2.55M`（`w_HT = 1.0`, `rn_log_u7 = 0.0`）一次消除所有抽样方差。
3. **强制等算力与全链路独立种子契约**：任何新预训练（Phase-0C 或 `Pure-SSL`）必须配对**同总曝光/同 GPU-h 从头训练对照**；任何进入 `Gate 4` 与 `WhitenedQuadraticNSBIEngine` 认识论协方差的家族，必须包含 **$M \ge 4$ 颗从不同随机种子独立完成（含预训练）的全链路种子**。
4. **强制同精度与配对统计/算力报告**：同一家族统一精度（优先 H100/A100 `bfloat16`，禁用 MI100 `fp16` 与 H100 `bf16` 混拼方差）；每项声明附带 `Dev-Val` 配对 McNemar、配对 DeLong、`chunk_id` 块自助法（`B=2000`）95% CI 以及实测单事例 GFLOPs / 总 FLOPs / GPU-h / 峰值显存。
5. **NSBI `Gate 1 / Gate 2` 严格化与 `Stage-2` 裁决**：对 `Bag5ResMLPCARLCalibrator` / `FusedRegimeISpline` 施加逐箱有效样本量 `N_eff,bin` 护栏并扫描更紧 `g_max_cap ∈ [4.5, 5.5]`，双轨报告未修正 `raw Gate 2` 与参数自助法误差带；对 Stage-2 尾部头执行严格配对 McNemar 门禁（无显著正增益则裁剪或改用半解冻低秩旁路）。
6. **`Pinpoint_G4@48a9e3d` 域迁移硬防线**：修复双重饱和开关、加上真实 `17/580 μm` 磁谱仪涂抹与 `0.1 mm` 去重、重写全量 `16,489` 暗像素/事例截断模拟器、消融 `dbbdb51` 时间伪影，并持续以非封存 `v6_clean_v3 (train/val)` 监测跨模拟器版本的物理迁移稳健性。
