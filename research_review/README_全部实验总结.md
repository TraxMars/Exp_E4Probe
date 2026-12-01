# 半监督医学图像分割：全部本地实验记录与持续更新总汇

> **本文件是整个研究项目唯一的持续更新总汇。** 最近更新：2026-11-25（Asia/Shanghai）。历史实验复盘主体与原始汇总附件截至 2026-11-13；之后的新实验轮次持续追加在本文末尾，并同步更新本节摘要和对应 `TASK_STATE.md`。
>
> 每个预先定义的正式实验矩阵完整结束、结果文件核验并生成最终报告后，都要在本文新增一个独立轮次总结，记录设计与配置、完整运行矩阵、对照结果、多 seed 统计与判据、诊断、结论、限制和结果路径。保留既有历史章节，不用新结果覆盖旧结论。尚未完成的轮次只更新进度并明确标记“进行中”，不提前下收益结论。
>
> 本文依据本地源码、配置、正式结果 JSON、训练/验证日志和各阶段报告整理。它覆盖已有研究路线及其主要消融，合并复制目录与同一实验的阶段性报告。**目录副本、重新汇总、恢复训练、smoke 和独立复现分别处理。** 不把“实现通过”写成“方法有效”，不把离线分析写成训练收益。原始数值台账与来源哈希见 [2026-11-13 历史汇总附件](实验汇总附件_2026-11-13/)；附件是当时的冻结快照，不替代后续轮次报告。

## 0. 请 GPT 先读这一节

### 0.1 我目前在研究什么

研究任务是半监督医学图像分割，主要在 **LA 左心房 MRI** 和 **Pancreas-CT** 上进行，另有 BraTS19 本地二分类数据与早期 ACDC 实验。当前没有已经验证成功的新增主方法。

早期主线是：找到有标签图像中与边界相关的通道、梯度或原型，再传递给无标签图像，或者用它指导无标签分支。为此尝试了 BTV/BGS/CBCD/梯度评分/边界贡献、显式匹配、原型插值、特征混合、通道丢弃、交叉注意力及多种边界辅助监督。

反复对照后，**这些具体通道评分与传递方案没有建立优于随机选择、打乱对应或不交互的跨数据集稳定收益**。这支持停止继续微调已有方案，不等于证明所有边界学习或所有跨图像交互无效。

后续转向无标签监督本身：比较损失归一化和伪标签目标，分析 Teacher 的高置信错误，拆解 Teacher 推理方式，并开展训练中的 Teacher 去噪。

### 0.2 当前最重要的结果（2026-11-25）

| 内容 | 目前能支持的判断 | 不能据此声称什么 |
| --- | --- | --- |
| LossNorm-MSE | LA/Pancreas 上比未归一化 MSE 有数个百分点收益，受控复跑重现；BraTS 为负 | 尚不能把全部收益归因于放大无监督项；尚未完成 MSE/PL × LossNorm 的统一多 seed 析因 |
| BFAStrong | 强度扰动、噪声与 LCC 伪标签 CE 的组合，在三个数据集的单 seed 对照中方向一致 | 三个组成没有拆开验证；没有证明可直接迁移到当前 PL 基线 |
| MT_DS_PL / V0 | 3 seed：LA **89.38 ± 0.20**，Pancreas **80.64 ± 0.16** | 这是已稳定记录的对照，不代表已经证明它是所有本地基线中最强的 |
| 伪标签误差解剖 | GT 边界带中约 21%–23% 的 Teacher 标签错误，其中约七成置信度超过 0.95；扰动一致性比熵更能排序这类错误 | 置信度筛选不能清除大部分这类错误，但不能泛称所有置信度方法完全无效 |
| T0 离线推理拆解 | 冻结 Teacher 上关闭 Dropout、多次预测或重叠平均可提高 Pancreas 伪标签 Dice | 离线伪标签改善不等于重训后的 Student 测试改善 |
| C1 编码器边界 probe | E4/E3 × 两数据集 × 3 seed 已完成；均未通过预定判据，已停止 | 不应继续引用更早单 seed 的 E4 正信号作为已确认收益 |
| **最新 Teacher 去噪 A0/A1/A2** | 六组均已完成 15000 步。**A1 关闭 Teacher Dropout 后两数据集后期严重退化；A2 四次 MC 平均的 best 不升，Pancreas 末段/终点改善，结论不确定** | 不能继续沿用“只关 Dropout 是可直接采用的零成本训练修正”这一旧建议；不能宣布 A2 已有效 |
| **C3 边界特征迁移首轮** | 24/24 完成并生成报告；CBCD 未通过预设收益判据 | 只支持“当前最小迁移未证实优势”，不能外推到所有边界迁移 |
| **Pancreas E4 λ 权重对照（已完成）** | 6/6完成；λ=.015 Δ+0.41 pp、λ=.060 Δ+0.42 pp（各3 seed），配对区间均跨0，预设判据未通过 | 不能外推到E3或LA；test.list同时用于选模和报告 |
| **C3 λ=.015 后续消融（已完成）** | 4/4完成并核验；Pancreas/seed42上CBCD比sham低0.304 pp，比Random低0.379 pp，比Bottom低0.250 pp | 单seed探索性结果，不能替代原C3三seed结论 |

Teacher 去噪轮次没有启动 seed500/1337；目前仅 seed42。这一点与 V0/C1 的 3 seed 结果不同。C3 与新权重对照队列状态见第 19 节和 [E4Probe 状态文件](Exp_E4Probe/TASK_STATE.md)。

### 0.3 阅读时必须保留的边界

1. 大多数早期方案只有单 seed；同 seed 复跑也曾相差约 0.3–1.2 个 Dice 百分点。小差值不能自动解释为方法收益。
2. LA/Pancreas 沿用 **test.list 在线选模，再在同一列表报告 best 模型成绩**。下文的 test/best 属于该开发协议，不是独立最终测试。
3. BCSI 系列主要评估 EMA Teacher 且使用 LCC；后来的 MT_DS/PL 系列主要评估 Student，nms0 为主。跨家族绝对成绩不能直接用于因果比较。
4. 隐藏 U-GT 在明确标注的 oracle 诊断、解剖和离线评估中使用，不参与优化目标、伪标签生成或实际通道选择。早期 loader 可能物理读取 U label，这与使用它训练是两个问题。
5. 冻结模型诊断中的相关性、梯度负余弦、消融敏感性和边界读出能力，各自都不能替代重新训练后的分割收益。
6. 所有历史建议只代表当时的候选。本文将“已执行”“按判据停止”“未验证”分开说明。

### 0.4 希望 GPT 如何使用本文

请先理解基线家族、各实验改变了什么、对照是否匹配，再讨论研究方向。分析时区分实测事实、统计描述、机制假设和下一步建议；如建议重启已失败路线，需要说明与已有实验的实质差异。不要把不同数据集、不同 seed、不同 checkpoint、不同后处理或离线/训练指标混在一张“提升表”中。

最终研究产出、投稿目标、截止时间及必须覆盖的数据集，在已有材料中没有明确确定；本文不代为假定。

## 1. 数据、指标与实验协议

### 1.1 数据设置

| 数据集 | 训练病例 | 10% 标注 | 20% 标注 | 常用 patch | 在线选模 | 最终评估 |
| --- | ---: | ---: | ---: | --- | --- | --- |
| LA | 80 | 8 L + 72 U | 16 L + 64 U | 112×112×80 | test.list，20 例 | 同一 test.list |
| Pancreas | 62 | 6 L + 56 U | 12 L + 50 U | 96³ | test.list，20 例 | 同一 test.list |
| BraTS19 | 250 | 25 L + 225 U | 50 L + 200 U | 96³ | val.list，25 例 | test.list，60 例 |
| ACDC（早期 2D） | 按患者划分 | 7 个标注患者 | 14 个标注患者 | 以旧 2D 配置为准 | 旧验证协议 | 部分最终测试，见 §5.4 |

BraTS19 是本地单通道、二分类预处理版本，不等于标准多模态、多类别 BraTS 全任务。20% 只在部分基线完成，不应默认所有方法都做过。

### 1.2 指标与数值口径

- 本文 **Dice/JC 用百分数，差值用百分点（pp）**。JSON 常为 0–1，已乘 100；HD95/ASD 沿用本地代码，以体素为单位。
- 后期 PL 系列的 nms0 是不做最大连通域处理；nms1 是保留最大 26 连通域。训练伪标签是否使用 LCC 与测试是否使用 LCC 是两个独立开关。
- 后期 Student 滑窗：LA patch 112×112×80，stride 18/18/4；Pancreas 96³，stride 16/16/16。累积 softmax 概率后阈值 0.5。
- MT_DS 系列一般从第 800 步起每 200 步验证，至 15000 步共 72 次。末 5 次为 14200/14400/14600/14800/15000；本文另标“末 10/15 次”时按该窗口计算，不能互换。
- **best 模型、15000 步终点模型、末段验证均值是三个不同结果**。没有保存或测试终点模型时，只能称“终点在线验证”。
- 多 seed 的“±”表示 seed 均值的**样本标准差**。单个 JSON 中病例间的 `dice_std` 不能拿来充当 seed 标准差。
- 空预测的距离指标存在版本差异：旧 BCSI 可记 100；MT_DS/LossNorm 可记 null 并只平均可定义病例；PL 按 DuCiSC 记 0。完整结果需同时看有效病例数/空预测数，不能把距离下降自动视为改善。

### 1.3 常用骨干与训练

后期 MT_DS、LossNorm、PL 的共同底座是 DuCiSC BN VNet、四尺度深监督、SGD 恒定 lr=0.01、momentum=0.9、weight decay=1e-4、15000 步、batch=2L+2U、Student 分别前向 L/U、Teacher 参数 EMA 上限 0.99。Student/Teacher 的独立 Dropout3d(p=0.5) 是主要一致性扰动；基础裁剪/旋转/翻转继续保留。

早期 BCSI 使用其原生 VNet、30000 步、EMA=0.9、weight decay=1e-5，Student 的 batch 与 BN 路径不同；无监督权重上限 0.1，通过 `iteration//150`、rampup=200 渐增。原版还使用 poly warm restart，固定 LR 是另一个对照。

来源：[MT_DS](Baseline/MT_DS/README.md)、[LossNorm](Baseline/MT_DS_LossNorm/README.md)、[PL](Baseline/MT_DS_DICE/README.md)、[BCSI 审计](BCSI_EXP/BCSI_Baseline_BGCE/BASELINE_AUDIT.md)。

## 2. 目录关系、命名与时间线

### 2.1 目录的实际含义

| 目录 | 内容与定位 |
| --- | --- |
| `DuCiSC-main/DuCiSC-main` | 上游参考实现；本地没有在该目录发现独立的本次训练结果，不把论文结果当本地复现 |
| `Dataset` | 数据和划分来源，不是新增实验方法 |
| `Baseline/BCSI_Baseline` | 精简 BCSI 得到的 MT 与固定 LR 基线 |
| `BCSI_EXP/BCSI_Baseline_BGCE` | BCSI 主线：边界通道分析、BGS 引导、可靠性、供体/原型与 SupCon |
| `BCSI_EXP/BCSI_Baseline_BFAStrong` | 强扰动+伪标签，W003 移植与 ForwardBN 对照 |
| `BCSI_EXP/*Multi-scale_Boundary-Guided*` | 五层边界监督、BFA 四层重构与解码器深监督 |
| `MT+DuCiSC+BGCE/MT-DuCiSC` | 旧单输出 MT-DuCiSC：probe、CBCD、W003、BDD 和匹配消融 |
| `Baseline/MT_DS`、`Baseline/MT_DS_LossNorm` | 保留的 MSE 无归一化/有归一化基线 |
| `Exp_BCCP/MT_DS`、`Exp_BCCP/MT_DS_LossNorm` | 同一批早期基线的工作副本，不能与 Baseline 目录重复计为独立实验 |
| `MT_DS_LossNorm_Boundary` | Stage0、Stage1A/B/C0/C1/C1.5、T1 边界训练 |
| `MT_DS_LossNorm_Channel` | D0 完整性、D1 梯度与动态、D2 E3 交互；其旧 stage1 目录是 Boundary 副本 |
| `Boundary_exp/MT_DS` | A1、独立边界头、E4/D3、M0、D3 L→U v1/v2 |
| `Exp_BCCP/PlanA_BCCP` | 已归档 BCCP Step1/1b/1c/2；其中 `Results` 符号链接指向旧基线 |
| `Baseline/MT_DS_DICE` | 当前 PL 基线 V0，正式 3 seed 结果在 `Results_baseline_pl` |
| `Exp_BCCP/MT_DS_DICE` | V1、边界误差解剖、T0；目录名 DICE 实际使用 CE+Dice |
| `Exp_E4Probe/MT_DS_PL_C1` | C1 编码器 E4/E3 probe，12 个正式 run |
| `Exp_TeacherDenoise/MT_DS_PL_TD` | Teacher 去噪 A0/A1/A2，6 个正式 run |

后续项目复制保留的 `Results/seed_42`、`analysis/stage1*`、`source_snapshot` 以及分析报告的 `inputs`，不能只按路径数认作新的独立训练。

### 2.2 演进关系

```text
BCSI 纯 MT
 ├─ BTV/BGS → BGS 引导 → R0/R0.5/D0 → R1-S0/R1-D1 → T1-A SupCon
 ├─ 固定 LR → BFAStrong → W003 移植 → Teacher BN / ForwardBN 审计
 └─ 五尺度边界 A/B → BFA 四头 A2/B2 / Decoder C

旧 MT-DuCiSC → BoundaryProbe → CBCD / Transfer W003 → BDD / 显式匹配消融

DuCiSC 精简 → MT_DS(MSE) ↔ MT_DS_LossNorm(MSE)
 ├─ LossNorm_Boundary：Stage0 / 1A / 1B / C0 / C1 / C1.5 → T1
 ├─ LossNorm_Channel：D0 / D1-A / D1-B → D2 E3 L→U
 ├─ Boundary_exp：A1 / 独立头 / E4 / D3 → M0 / L→U v1 → v2
 └─ PlanA_BCCP：Step1 / 1b / 1c / 2 → 停止、归档

MT_DS_PL(V0，3 seed)
 ├─ V1 只观测的 L←U 探针 → 停止
 ├─ Teacher 误差解剖 → T0 离线推理拆解
 ├─ C1：E4/E3 编码器边界监督，3 seed → 停止
 └─ Teacher 去噪：A0/A1/A2，seed42 → A1 不通过；A2 不确定
```

日期大致为：BCSI 与旧 MT-DuCiSC 10 月上中旬；MSE/LossNorm 与梯度诊断 10-21 起；Boundary/Channel 10 月下旬；BCCP 11-02～11-04；V0/V1/解剖 11-05～11-06；T0/C1 11-11～11-12；Teacher 去噪 11-12～11-13。

**同名消歧**：Stage1C 的 C1 是冻结 Transition 诊断，`Exp_E4Probe` 的 C1 是重训编码器 probe；D2 可以指网络层或 Channel 项目的实验阶段；Teacher 去噪 A1 与 Boundary_exp A1 不是同一个实验。下文均写出所属路线。

## 3. 基线：每次改变方法前，实际对照是什么

### 3.1 BCSI 原生 MT、固定 LR、BFAStrong

BCSI 原发布代码没有完整可运行的 MT 路径。本地从其框架移除 SSP、CR、BCI，保留骨干、采样器、普通增强、CE+Dice、概率 MSE 与 EMA，建立论文消融含义下的 MT。

下表是**在线验证最佳 Dice**。LA/Pancreas 为 test.list；BraTS 为 val.list。原生 MT 的两个数字对应 seed42/500；固定 LR/BFAStrong 只有 seed42。

| 数据集 / 标注比例 | 原生 MT seed42 / seed500 | 固定 LR 0.01 | BFAStrong | BFAStrong − 固定 LR |
| --- | ---: | ---: | ---: | ---: |
| LA 10% | 87.36 / 86.86 | 87.78 | 89.49 | +1.70 |
| LA 20% | 88.94 / 89.36 | 90.03 | 91.12 | +1.09 |
| Pancreas 10% | 73.34 / 73.90 | 73.98 | 78.12 | +4.14 |
| Pancreas 20% | 78.71 / 78.46 | 78.93 | 81.14 | +2.21 |
| BraTS 10%（val） | 83.88 / 82.96 | 83.92 | 86.45 | +2.53 |
| BraTS 20%（val） | 85.96 / 83.95 | 86.35 | 87.03 | +0.68 |

差值由未舍入日志计算再取两位。旧复盘把 LA10 的 +1.70233 写为 +1.71；按原始日志应约为 **+1.70**，不影响判断。BraTS 固定 LR 的最终 **test** 则为 84.05/84.50，与表中的 val 83.92/86.35 不同。

来源：各 `fold_0/log.txt`，本次提取见 [在线日志台账](实验汇总附件_2026-11-13/online_logs.csv)；固定 LR 的独立测试见 [原 CSV](Baseline/BCSI_Baseline/Results/fixed_lr_0p01_seed42/summary.csv)。BFAStrong 设计详见 §6。

### 3.2 MT_DS 与 MT_DS_LossNorm

两者使用同一四尺度 VNet、相同数据与训练设置，seed42，从头训练六种设置。

```text
S = mean_4_scales((CE(Student_L, GT) + foreground Dice)/2)
U = mean_4_scales(MSE(softmax(Student_U), stopgrad(softmax(Teacher_U))))

MT_DS：          L = S + 0.3 U
MT_DS_LossNorm： L = S/stopgrad(S) + 0.3 U/stopgrad(U)
```

前 2000 步关闭 U 项。LossNorm 分母 clamp_min(1e-8)，先聚合四个尺度再分别归一化 S/U；不是每头独立归一化，也不是直接对梯度范数归一化。

| 数据集 / 标注 | MT_DS test Dice | LossNorm test Dice | 差值 | MT_DS / LossNorm HD95 | MT_DS / LossNorm ASD |
| --- | ---: | ---: | ---: | --- | --- |
| LA 8 L | 87.75 | 91.12 | +3.37 | 10.99 / 5.24 | 2.82 / 1.80 |
| LA 16 L | 90.37 | 91.70 | +1.33 | 6.54 / 4.77 | 1.76 / 1.66 |
| Pancreas 6 L | 77.94 | 81.54 | +3.60 | 9.61 / 6.40 | 1.83 / 1.67 |
| Pancreas 12 L | 81.72 | 83.48 | +1.76 | 6.43 / 4.44 | 1.34 / 1.80 |
| BraTS 25 L | 85.54 | 85.23 | −0.31 | 8.04 / 10.39 | 1.50 / 2.27 |
| BraTS 50 L | 86.55 | 84.95 | −1.60 | 7.38 / 8.47 | 1.65 / 1.93 |

这里都是 best Student 的 test 结果，不把 BraTS 的 val 峰值混进来。LA/Pancreas 受控复跑也重现 LossNorm 收益，见 §9.3；但它不是多 seed 普适验证。

来源：[MT_DS 六组](Baseline/MT_DS/summary/results.md)、[LossNorm 六组](Baseline/MT_DS_LossNorm/summary/results.md)。

### 3.3 当前 MT_DS_PL / V0

V0 把 U 项从概率 MSE 改成同尺度 Teacher argmax 的 CE+前景 Dice，取消 LossNorm：

```text
S = mean_4_scales((CE + foreground Dice)/2，目标为 L-GT)
P = mean_4_scales((CE + foreground Dice)/2，目标为各尺度 Teacher argmax)
L = S                 第 1–2000 次更新
L = S + 0.3 P         第 2001–15000 次更新
```

没有置信度 mask、强度强增强、copy-paste、通道交互或训练伪标签 LCC。Teacher 保持 train：BN 用当前 U batch，Dropout 开；EMA 只更新参数。历史 V0 的 Teacher 与 Student 共用外部 Torch 随机流。

| 数据集 | seed42 | seed500 | seed1337 | 3 seed 均值 ± SD | 平均 HD95 | 平均 ASD | 末 5 次验证均值 ± SD |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| LA | 89.20 | 89.59 | 89.35 | **89.38 ± 0.20** | 9.07 | 2.27 | 88.65 ± 0.61 |
| Pancreas | 80.49 | 80.61 | 80.80 | **80.64 ± 0.16** | 5.98 | 1.73 | 78.92 ± 0.78 |

均值 best 比末 5 次高约 0.73/1.72 pp。该 3 seed 基线是后续 C1 的实际配对对照；最新 Teacher 去噪采用隔离 RNG，必须重训同轮 A0，不能用本表代替。

源码 commit：`49758b351377f2f5214a9ad2d9940e9a9b07d3cf`。来源：[PL README](Baseline/MT_DS_DICE/README.md)、[正式结果](Baseline/MT_DS_DICE/Results_baseline_pl/)。

## 4. BCSI_BGCE：从边界通道到供体—接收方补偿

这一系列大部分冻结诊断都使用 LA10、seed42、8 个已参加训练的有标签病例、每例 3 个固定 patch。冻结 Teacher 多为 iter27000。病例级 bootstrap 不会消除模型已经见过这些病例的偏倚。

### 4.1 BTV 稳定性与边界特异性审计

**问题**：特征通道在 GT 边界内外两侧的标准化均值差，是否跨病例稳定；这种稳定性是否意味着通道具有边界专属性。

**做法**：在 x2/x3/x4 计算 BTV，比较 signed cosine、Top12.5% Jaccard 和打乱控制；再加入 near/far/global 区域与 BGS（边界梯度选择性）排名对照。

**结果**：BTV signed cosine 约 0.86–0.92，shuffle 0.04–0.36；Top-K Jaccard 0.37–0.58，随机约 0.07。near–global cosine 约 0.50、far–global 0.88；BGS 跨病例 Spearman 约 0.58，但 BTV 强度与 BGS 排名 Spearman 约 −0.03。

**判断**：整体方向有重复性，具体 Top-K 随病例变化；“BTV 高就是边界通道”没有成立。这是表示诊断，没有新训练成绩。

来源：[BTV 审计](BCSI_EXP/BCSI_Baseline_BGCE/analysis/results/LA_10pct_seed42/audit_report.md)、[特异性报告](BCSI_EXP/BCSI_Baseline_BGCE/analysis/results/LA_10pct_seed42_specificity/specificity_report.md)。

### 4.2 BGS-U：高 BGS 通道是否应该被增强

**做法**：冻结参数、BN 和 Dropout，仅缩放 decoder 输入 x3。定义一阶增益效用 `U = −∂L_boundary/∂a | a=1`，对预定高/中/低 BGS 通道施加 ±5% 扰动，用有限差分核对。Baseline EMA 为主，BGS 训练后的 EMA 为辅助。

**结果**：Baseline BGS–U Spearman **−0.1385**，95% CI [−0.2030, −0.0793]；高 BGS 组约 76% 一阶效用为负，+5% 增强约 75% 增加边界 CE。低 BGS 组也不是整体适合增强：其平均增强收益仍为负，高低组收益差区间跨 0。

**判断**：边界选择性不等于应增强的方向；不能据此反向提出“统一增强低 BGS”已有效。

来源：[BGS-U](BCSI_EXP/BCSI_Baseline_BGCE/analysis/results/experiment_bgs_utility/run_cuda_20261009_1713/experiment_report.md)。

### 4.3 BGS-U2：跨病例迁移增益权重

**做法**：固定其他两个病例作为 donor，生成其平均 BGS 权重，对 receiver 比较 no gain、true、20 次 shuffle、uniform。True 是 `x3'=(1+0.1w)x3`；shuffle 保持权重分布，uniform 只匹配平均权重。

**结果**：Baseline 上边界 CE 收益（不增强损失 − 增强损失）为 true **−0.04825**、shuffle −0.04501、uniform −0.04320，三者都使 8/8 病例变差；true−shuffle 优势 −0.00323，区间跨 0。辅助 Experiment A checkpoint 中 true 相对 shuffle 有局部优势，但绝对收益仍为负。

**判断**：冻结模型上没有建立直接迁移 BGS 增益的有效性；局部效应不等于训练因果效应。

来源：[BGS-U2](BCSI_EXP/BCSI_Baseline_BGCE/analysis/results/experiment_bgs_utility_v2/run_cuda_20261009_1757/experiment_report.md)。

### 4.4 实验 A：BGS 引导正式训练及 shuffle 对照

**做法**：在 BCSI MT 上，从 L-Student x3 得到 BGS 正签名，按 `(1+0.1w)` 缩放 U-x3；LA10、seed42、30000 步。对照是原 MT 与打乱通道对应、保持相同权重分布的 shuffle。

| 条件 | LCC best Dice |
| --- | ---: |
| MT | 87.36 |
| BGS 引导 | 86.29 |
| Shuffle | **87.94** |

**补充诊断**：对选出的两个 checkpoint 做完整 raw/LCC 配对推理，Guidance−Baseline 从 raw 的 **+0.37 pp** 反转为 LCC 的 **−1.07 pp**。异常病例 WSJB… 的 LCC Dice 差约 −19 pp。错误连在最大组件上时，LCC 不会自动修复它。x3 的无标签缩放也可能经整批 decoder BN 影响有标签输出。

**判断**：未证明 BGS 对应关系优于打乱。后处理、单病例和 BN 耦合都需要与“选择规则有效”分开解释，当前没有完成这些因素的独立因果拆解。

来源：[引导设计](BCSI_EXP/BCSI_Baseline_BGCE/experiments/bgs_guidance_A/README.md)、[拓扑复核](BCSI_EXP/BCSI_Baseline_BGCE/analysis/results/experiment_A_diagnosis_v2/diagnosis_v2_report.md)。

### 4.5 R0：Teacher 自身能否定位需要修正的位置

**做法**：原图及 x/y/z 翻转共四次冻结 Teacher 预测，逆变换后计算概率差 D；比较熵 H、D、(H+D)/2、乘预测边界距离先验、随机和纯位置先验。在读取评价 GT 前封存风险图与同预算候选。

| 信号 | 全域错误 AP | Top1% 边界错误召回 |
| --- | ---: | ---: |
| 随机 | 0.0131 | 约随机水平 |
| 边界距离先验 | 0.1953 | — |
| 熵 | 0.3445 | 0.3390 |
| 翻转不一致性 D | **0.7890** | **0.6678** |
| H+D | 0.6224 | 0.4723 |

**判断**：D 的小预算排序更好；但组合在 Top5% 预算的边界召回约 0.96，高于 D 的约 0.87，不能说组合在所有预算均无价值。数据只有训练过的 8 例，尚不是独立验证或训练收益。

来源：[R0](BCSI_EXP/BCSI_Baseline_BGCE/analysis/results/experiment_receiver_R0/run_20261012_verified/experiment_report.md)。

### 4.6 R0.5：把可靠性映射到特征尺度

**做法**：把原风险图用 average/max pooling 或 trilinear 映射到 x3 的 4³ 网格，固定同预算，评价“存在错误”“错误比例≥10%”及实际错误体素覆盖，不改变特征。

**结果**：Max-D 的 any-error AP 约 **0.9503**，严重错误 AP 0.7593，Top2% 错误覆盖 40.54%、Top5% 79.43%。Trilinear-D 的 Top2% 覆盖更高，为 47.66%，但整体 AP/远 FP 稳健性不同。Max-D Top2% 高置信错误覆盖只有 46.69%，仍遗漏约一半。观察到 z 方向异常，不能擅自把张量轴当已验证的解剖方向。

**判断**：风险映射方式会改变排序和覆盖，选择 Max 是探索性权衡；原尺度 AP 与网格尺度 AP 目标不同，不能直接把 0.789→0.950 当成方法提升。

来源：[R0.5 最终恢复报告](BCSI_EXP/BCSI_Baseline_BGCE/analysis/results/experiment_receiver_R05/run_20261013_150525/recovery_20261013_165125/experiment_report.md)。

### 4.7 D0-A：Boundary Contribution 选择供体通道

**做法**：冻结模型，逐通道施加 0.95/0.5/0/空间均值替代；以边界 CE 的变化排序，留一病例评估。比较 Boundary Contribution、BGS、全图 CE、20 次随机、激活能量；另训练固定逻辑回归 probe 判断选中通道的边界读出能力。

**结果**：K=8 联合移除时，Boundary Contribution 令边界 CE 增加 **1.0456**，随机仅 0.0360；但 probe AUROC **0.7913 vs 随机 0.7893**，差值区间跨 0。K=16 也没有稳定优于随机的读出增量。

**判断**：找到了对当前 decoder 重要的通道，未证明它们有额外边界语义、适合作 donor，或能迁移获益。

来源：[D0-A](BCSI_EXP/BCSI_Baseline_BGCE/analysis/results/experiment_donor_D0/run_20261013_174351/experiment_report.md)。

### 4.8 R1-S0 / R1-D1：供体原型插值及机制诊断

**做法**：LOCO donor 的前景/背景边界原型与 receiver 标准化余弦匹配；在 D→Max→Top2% 候选域插值，α=0.02/0.05、逐位置相对 L2 cap=0.1。对照含反向匹配、非边界原型、数量/能量匹配、自身原型、随机 mask/匹配；D1 补充 multi-prototype、local NN 与严格 FP32 方向导数。

**结果**：主 true-boundary 在 α=.02 时边界 CE 收益 **−0.000505**，仅 1/8 病例为正；nonboundary 为 +0.000534、6/8 为正，但其净纠正和 Dice 也没有稳定收益。True 纯侧匹配准确率 **65.67%**，背景侧仅 56.15%；Q 均值 0.863、约 73% 饱和，正确性 AUROC 却只有 0.553。donor 与 Teacher 冲突时，donor 正确率 **25.38%**，Teacher 74.62%。True 残差约 53.57% 的位置与损失下降方向相反。Multi/local 相对有害 true 更好，但相对不修正的区间仍跨 0。

**判断**：语义可靠性、修正方向、拒绝条件均未解决；没有进入完整 MT 训练的证据。标签交换在该对称规则下数学等价，不能算有效的语义消融；后续反向匹配才打破此对称。

来源：[R1-S0](BCSI_EXP/BCSI_Baseline_BGCE/analysis/results/experiment_R1_S0/run_20261013_2055/experiment_report.md)、[R1-D1 机制结论](BCSI_EXP/BCSI_Baseline_BGCE/analysis/results/experiment_R1_D1/run_20261014_1737/mechanism_diagnosis.md)。

### 4.9 T1-A：有标签边界 SupCon 正式训练

**做法**：L-x3 接 64→64→32 投影头，用半径 3 GT 边界、4³ 平均后的前景/背景纯度≥.75/≤.25，最多每 patch 每类 64 点做 SupCon，temperature=.1、λ=.01。仅辅助训练，Teacher/推理仍为原 VNet；LA10、seed42、30000 步。

**结果**：LCC best Dice **85.80**，低于 MT 的 87.36，约 −1.55 pp；最佳点仅第 1400 步，7 例改善、13 例退化。投影空间类间分离增强，但没有转成分割收益。

**判断**：该具体边界对比学习配方未通过。不是所有对比学习的普遍否定。

来源：[设计](BCSI_EXP/BCSI_Baseline_BGCE/experiments/t1_boundary_supcon/README.md)、[正式复核](BCSI_EXP/BCSI_Baseline_BGCE/Results/T1A_boundary_supcon_seed42/analysis_review_20261020/analysis_report.md)。

## 5. 旧 MT-DuCiSC：BoundaryProbe、CBCD、W003 与 BDD

### 5.1 基线和方法

这是从 DuCiSC 派生、**移除四尺度输出**的旧单输出 MT：有标签 CE+Dice，U 为 Teacher 硬伪标签 CE+Dice，权重 .3，去掉原型/混合/LossNorm；seed1337、15000 步。不要与后来的四尺度 PL 视为同一实现。

Probe 在 L-x4 接 `Conv3→BN→ReLU→Conv1`，监督 GT 形态学边界，balanced BCE+Dice。CBCD 用 `mean(|F·∂L_boundary/∂F|)` 选 Top16 donor。W003 先把 donor 边界统计池化为 token，再经 MLP/gate，向 U-x4 的**伪边界膨胀区域×Teacher 熵**注入残差；不是直接跨患者复制整幅特征。

BDD 是 receiver 侧的边界缺失评分；MatchedCurrent 在当前 donor 池按描述符余弦配对，RandomPair 和 NoSimilarity 分别打乱配对/取消相似度。它们仍依赖同一套边界补偿假设。

### 5.2 LA10，seed1337

下表为旧协议 best Dice；多数已能与测试日志对应，早期普通 Probe 与匹配消融的部分值来自在线日志。

| 条件 | Dice | 设计差异 |
| --- | ---: | --- |
| Probe 权重 0（W000） | 87.22 | 近似纯 MT 对照 |
| 普通 BoundaryProbe | 87.27 | 早期 probe 配方 |
| Probe W003 | 88.29 | 边界损失 λ=.03 |
| Transfer W003 | **88.88** | 在 probe 上增加 CBCD donor 与局部补偿 |
| RandomDonor | 88.58 | 随机供体通道 |
| BottomDonor | 87.94 | 低 CBCD 供体 |
| NoBoundary | 88.25 | 去掉边界空间 mask |
| NoUncertainty | 86.89 | 去掉不确定性 mask |
| BDD | 88.47 | BDD 选择 receiver |
| MatchedCurrent | 88.63 | 当前 batch 显式相似度匹配 |
| RandomPairCurrent | 88.74 | 同池随机配对 |
| NoSimilarity | 87.45 | 不用相似度匹配 |
| BottomBDDReceiver | 88.48 | 低 BDD receiver |
| RandomReceiver | 88.52 | 随机 receiver |

**判断**：W003 对 Probe 的单 seed 增量约 +0.59，但 random donor/pair 接近主方法，没有建立复杂供体选择与匹配的附加价值。

### 5.3 BraTS 与 Pancreas

BraTS 的在线 val 与独立 test 不同，完整消融如下，S001/S003/S005 表示补偿强度命名。

| BraTS 条件 | best val Dice | 最后在线 Dice | best checkpoint 的 test Dice |
| --- | ---: | ---: | ---: |
| Probe W003 | 87.38 | 85.96 | 85.42 |
| Transfer W003 | 85.42 | 81.33 | 84.98 |
| RandomDonor W003 | 87.29 | 86.50 | 86.13 |
| BottomDonor W003 | 86.61 | 83.29 | 85.13 |
| Transfer S003 | 87.45 | 86.43 | 85.54 |
| Transfer S005 | 85.99 | 83.43 | 86.69 |
| RandomDonor S005 | 86.99 | 85.66 | 85.39 |
| BottomDonor S005 | 86.57 | 85.15 | 85.69 |

**Pancreas 的旧基线本身失败**。严格终点复测，纯 MT 为 **34.10**，Probe W003 13.88、Transfer W003 17.91、RandomDonor 38.96、BottomDonor 31.38。Probe W001/Transfer W001 的早期 best 分别 57.79/42.60；其他条件也多在 1400–2400 步达到低峰值后退化。不能把这些数字当正常基线上的有效消融，更不能据此选 Pancreas 的 probe λ。

### 5.4 ACDC 与证据限制

ACDC 旧 2D 在线 best：Probe W003 **89.22**、Transfer W003 89.25、Transfer S001 89.16。可找到 Probe 最终 40 样本测试 **88.88**、Transfer S001 测试 **88.00**；Transfer W003 的收尾测试出现 `ImportError: test_single_volume`，缺少对应成功最终测试证据。在线 20 样本与最终 40 样本不能直接混用。

来源：[旧 README](MT+DuCiSC+BGCE/MT-DuCiSC/README.md)、[历史在线汇总](BCSI_EXP/BCSI_Baseline_BFAStrong/analysis/results/MT_DuCiSC_comparison_20261020/historical_metrics.csv)、[旧测试日志提取](实验汇总附件_2026-11-13/legacy_test_logs.csv)。旧路径 `/home/duanxuelong/...` 是原运行 provenance；不代表目前存在另一份本地独立实验。

## 6. BFAStrong：有效的组合改动，以及 W003 移植中的混杂

### 6.1 强扰动与 LCC 伪标签

**问题**：在更强的无标签训练基线上，边界迁移是否还有价值。

**做法**：在固定 LR BCSI MT 上，仅给 U-Student 加强度变换与高斯噪声，Teacher 仍用弱输入；额外以 Teacher 的 LCC 硬伪标签做 CE，同时保留概率 MSE：

```text
x' = αx + β·mean(αx)，α~U(.5,1.5)，β~U(−.5,.5)
以 .5 概率添加高斯噪声，σ~U(0,.1)
L = .5(CE_L + Dice_L) + w(t)·(MSE_U + CE_pseudo_U)
```

整个 U batch 共用强度变换参数；不做 cutout、空间混合或 [0,1] 截断。伪标签阈值 .5 是分类，不是置信度过滤；全部体素参与 CE。

**结果**：六种设置与固定 LR 对照均为正，见 §3.1。10% LA/Pancreas/BraTS 约 +1.70/+4.14/+2.53 pp。这是早期 BCSI 中最大的跨数据集一致信号之一。

**限制**：只做了 seed42；“强扰动”“新增 CE”“伪标签 LCC”三个因素没有完整拆开。README 给出的建议对照不等于这些消融均已执行。

来源：[BFAStrong README](BCSI_EXP/BCSI_Baseline_BFAStrong/readme.md)。

### 6.2 TransferW003 移植

**做法**：保留 BFAStrong 目标，新增 x4 probe、CBCD；cbcd 组只训练边界头并记录评分，transfer 组增加 donor token→MLP→gate 局部残差。LA10、seed42、30000 步，边界权重 .03，补偿从 4000 步起、4000 步渐增至 .1。

| 条件 | best Dice | 30000 步在线 Dice | 末 10 次均值 |
| --- | ---: | ---: | ---: |
| 原 BFAStrong | 89.49 | 88.54 | 87.56 |
| CBCD/probe | 89.71 | 86.78 | 79.83 |
| Transfer | 87.80 | **67.14** | 68.83 |

**审计发现**：补偿公式本身可与旧版输出/梯度对齐，但移植路径改变了 Student 编码→Teacher→Student 解码的调用顺序与 Dropout RNG；整批 BN 导致 donor detach 并不隔离所有跨样本影响。另发现裁剪起点范围与 PyTorch2.9 完整 checkpoint 加载问题。

因此，“该次移植轨迹退化”是事实，“W003 本身造成全部退化”尚未成立。

来源：[迁移设计](BCSI_EXP/BCSI_Baseline_BFAStrong/TRANSFER_W003.md)、[移植审计](BCSI_EXP/BCSI_Baseline_BFAStrong/analysis/results/MT_DuCiSC_comparison_20261020/report.md)。

### 6.3 ForwardBN 2×2 受控训练

**做法**：固定新的前向顺序、初始化和严格确定性，交叉比较 Student 整批 B4/分开 L-B2 与 U-B2，以及零残差/transfer。四组 Teacher 都用原始弱视图 B4。零残差组也构建相同模块与计算路径；LA10、seed42、30000 步。

| 条件 | best Dice@步数 | 15000 步 | 30000 步 | 末 10 次均值 |
| --- | --- | ---: | ---: | ---: |
| A joint，zero | 88.47@9800 | 87.34 | 82.42 | 82.80 |
| B joint，transfer | **89.05@24400** | 87.45 | **85.25** | **85.12** |
| C split，zero | 84.84@8800 | 80.63 | 65.98 | 63.23 |
| D split，transfer | 84.84@8800 | 69.01 | 63.97 | 59.83 |

**判断**：在 joint 配对中，transfer 没有重现原来的大幅伤害，best +0.57、末段约 +2.31 pp；split 两组都后期失败。因此原始移植负结果受到路径/RNG/批次因素混杂，不能简单作为残差方法被证伪的证据。但此表也只有一个 seed、一个数据集，且新 zero 本身后期退化，不能宣布 transfer 稳定有效。split 同时改变 BN 更新次数和 Dropout 分配，不能唯一归因于 BN。

来源：[2×2 预设设计](BCSI_EXP/BCSI_Baseline_BFAStrong/experiments/forward_bn_ablation_20261020/README.md)、[本次日志重算](实验汇总附件_2026-11-13/online_logs.csv)。

### 6.4 Teacher BN 与训练时长诊断

冻结已有 checkpoint，使用训练图像重新校准 BN，可使部分后期 checkpoint 的 Dice 提高约 **0.9–2.7 pp**，不足以修复移植组全部退化。它说明 running statistics 是值得研究的因素，尚未构成当前 PL 的验证方法。

另一项时长分析发现：30k 是继承设置，`rampup=200` 的时间单位为 150 次迭代，权重约到 30k 才达上限，前 15k 的无监督权重累计量仅约全程 11%。因此“训练更久”和“无监督约束更强”在旧时间表中耦合。

来源：[BN 诊断](BCSI_EXP/BCSI_Baseline_BFAStrong/analysis/results/teacher_bn_diagnostics_20261020/report.md)、[训练时长](BCSI_EXP/BCSI_Baseline_BFAStrong/analysis/results/training_duration_seed42/analysis_report.md)。

## 7. BCSI 多尺度边界监督：A/B、A2/B2、Decoder C

### 7.1 五尺度 A/B

**做法**：在 Student E1–E5 各加 1×1×1 边界头；各尺度 GT 最近邻下采样后构造形态学边界，损失 `.5 BCE+.5 Dice`，五层平均，λ=.1。A(deep) 让每头梯度传回此前编码层；B(local) 用 autograd.grad 限制其仅更新对应编码阶段和头。Teacher/推理是原 VNet；LA10、seed42、30k，原 poly warm restart。

**结果**：A **85.51**，B **87.36**，原 MT **87.36**。B 只比 A 好，没有比 MT 好。

**设计局限**：在粗尺度先缩标签再用固定 3³ 核提边界，原图等效带宽会变厚，E5 边界覆盖约 **56%**，某些训练 crop 更高。这是目标设计问题，不是已经确认的梯度传播 bug。

### 7.2 四个 BFA 头与普通分割深监督

**做法**：A2/B2 改为 E1–E4 四个 `Conv3→BN→ReLU→Conv1` 头，把 logits 上采样到原图，监督**同一张原始分辨率 Laplacian 内侧边界图**；仍是 .5 BCE+.5 Dice、四头平均、λ=.1。A2 deep，B2 local。Decoder C 增加 /8、/4、/2 分割侧头，保留最终监督 1.0，侧头平均权重 .1，Teacher 仍无侧头。C 不等于后来的 MT_DS 四头等权平均。

| 条件 | best 在线 Dice | 30000 步 | 末 10 次 |
| --- | ---: | ---: | ---: |
| BFA Deep A2 | 87.41 | 86.17 | 85.80 |
| BFA Local B2 | 85.98 | 83.23 | 83.72 |
| Decoder DS C | 85.71 | 84.30 | 84.05 |

**判断**：A2 与 MT 接近，B2/C 更低；没有得到明显分割收益。三组有实际完整 30k 日志，不能沿用实现阶段 README 顶部“没有启动完整训练”的旧状态。BFAStrong 的强度扰动没有在这组 A2/B2 中默认启用；名称 BFA 指边界头适配，不是完整 BFA 方法。

来源：[A/B](BCSI_EXP/BCSI_Baseline_Multi-scale_Boundary-Guided/experiments/boundary_supervision/README.md)、[A2/B2/C](BCSI_EXP/BCSI_Baseline_Multi-scale_Boundary-Guided_BFA_Refactor/experiments/boundary_refactor/README.md)、[实际日志](实验汇总附件_2026-11-13/online_logs.csv)。

## 8. LossNorm_Boundary：冻结梯度归因与 T1 边界训练

### 8.1 Stage0：特征接口与计算图审计

增加可选特征返回、核验真实节点、skip 连接、参数 identity 和禁用诊断时的预测/梯度/BN/RNG。其用途是建立可审计的分析接口，没有新增方法成绩；Channel 目录复制的同名材料不算第二次独立发现。

来源：[stage_features](MT_DS_LossNorm_Boundary/analysis/stage_features/README.md)。

### 8.2 Stage1A：九阶段×四监督头参数梯度几何

**做法**：LA10、iter15000、同 checkpoint 的 Student/Teacher、eval、FP32；8L/16U，每例两固定完整 crop。分析 E1–E5、D4–D1 的代表参数对四个监督头梯度、病例重复性、逐通道 L/U cosine、PCA/聚类与 LossNorm 缩放。

**结果**：36 个阶段/头格子中 30 可达、6 结构不可达。D1 较稳定；最粗 D4 与最终 D1 的方向相似度可低至约 .08。D1 的通道 0/4/10/14 在当前样本中 L/U 均值区间为负，但这不是可普适的有害通道集合。LossNorm 不改变单 crop 正标量缩放前后的分量余弦，但会改变跨 crop 平均的权重。

**判断**：测到的是普通 CE+Dice/MSE 的参数梯度，不能命名为边界梯度。不可达不能填 0，也不表示该层无价值。

来源：[Stage1A FINDINGS](MT_DS_LossNorm_Boundary/analysis/stage1a_gradients/FINDINGS.md)。

### 8.3 Stage1B：显式边界目标是否有特异性

**做法**：同一 LA 模型和 crop，比较 1/2/3 体素 GT 边界带、匹配随机/内部区域，及 Teacher 边界目标/位置打乱。GT 内外侧平衡 CE，面积池化传播权重；在预定层做同能量的单通道/组干预，观察最终边界 CE、Dice 与轮廓 F1。

**结果**：最终头 GT 边界与普通分割的参数梯度 cosine **.964–.998**。B3 的 D1 双域对齐 .938，但随机区域 **.947**、内部 .918、打乱 Teacher .937 同样高。最终 hard Dice/F1 的小预算变化很小，未建立真实边界相对随机控制的统一优势。

**判断**：显式目标可计算，部分排名改变；高对齐本身不是边界专属性，也没有支持直接接入通道交互。

来源：[Stage1B FINDINGS](MT_DS_LossNorm_Boundary/analysis/stage1b_boundary/FINDINGS.md)。

### 8.4 Stage1C-C0：归因数值保真

**做法**：固定 2L+2U、五阶段、三剂量，区分 feature 梯度与 parameter 梯度；构造 native 6 邻接位置对，做零剂量噪声标定及 Taylor 预测/实际差分核对。1440 个目标差分、360 个单通道干预。

**结果与判断**：工程门槛通过，建立小扰动的局部数值合同；不回答真实边界质量、跨病例迁移或通道协同。没有正式训练。

来源：[C0](MT_DS_LossNorm_Boundary/analysis/stage1c_boundary_attribution/README.md)。

### 8.5 Stage1C-C1：局部 Transition 配对

**做法**：利用跨边界邻接端点的相对 logit transition，与相同端点多重集的置换配对、Region/Boundary CE、far 控制比较，检验局部配对是否提供边界专属信息。8L/16 crop，全部冻结。

**结果**：约 **94.17%** 位置对满足 margin=1，其中 **56.83%** 仍至少一个端点分类错误；只约束相对过渡，没有锚定绝对类别。响应不同于 CE，但不能稳定预测真实边界收益；D1 甚至出现 Transition 变差而真实边界 CE 变好的方向冲突。Far 匹配只覆盖约 49.6% 端点，控制并不完美。

**判断**：局部配对确实改变梯度，未证明额外真实边界质量价值；不进入 C2/C3 或新模型训练。

来源：[C1 FINDINGS](MT_DS_LossNorm_Boundary/analysis/stage1c_c1_boundary_specificity/C1_FINDINGS.md)。

### 8.6 C1.5：Anchor + Transition

**做法**：在相同端点加入相对 z=0 的分类 Anchor，比较 Anchor-only、Anchor+True、Anchor+Perm、Boundary CE 等，冻结诊断，不训练。

**结果**：Anchor 补足绝对分类目标，但 Transition 增量与 Anchor 的全参数梯度在 16/16 crop 为负，平均 cos **−.4766**，D1 约 −.8296；不能把这种冲突自动解释为有害。True 与 Perm 没有形成一致边界质量差异，部分绝对改善可由 Perm 重现。

**判断**：没有支持真实局部配对创新的额外价值；完成后停止继续冻结归因，若做训练则优先简单 Boundary CE 对照。

来源：[C1.5 FINDINGS](MT_DS_LossNorm_Boundary/analysis/stage1c_c15_anchored_transition/C15_FINDINGS.md)。

### 8.7 T1：2 体素平衡边界 CE + 联合 LossNorm

**做法**：L 的 2 voxel 内外平衡边界 CE 加入监督项后一起归一化：`N(S+λB)+.3N(U)`；B0 为原 LossNorm，T1-R 为匹配前景/背景数量的随机区域，T1-B 为真边界。λ 在初始化一次标定为辅助/原监督梯度约 10%：LA .04940，Pancreas .02574；四个新 run 均到 15000 步。

| 数据集 | B0 Dice | T1-R | T1-B | T1-B − B0 | BF1@2 的变化 |
| --- | ---: | ---: | ---: | ---: | ---: |
| LA | 91.12 | 91.07 | 90.93 | −0.19 | −0.15 pp |
| Pancreas | 81.54 | 81.02 | 79.99 | **−1.55** | **−3.79 pp** |

Pancreas T1-B−B0 的 Dice 病例配对 CI [−2.429,−.751]，但仍未覆盖 seed 不确定性。LA T1-B 的辅助/监督梯度比在训练抽样中位数漂移至 **70.48%**，新增归一化分母把原监督梯度分量缩到约 .569 倍；Pancreas 对应 33.54%/.768。

**判断**：本配方 **No-Go/Redesign**。固定 λ 不等于固定有效梯度预算；不能确定漂移就是退化原因，也不能据此否定所有边界损失。部分 Pancreas 有恢复事件，最终入选 best 与恢复前相同，不宣称恢复逐 batch 完全一致。

来源：[T1 FINDINGS](MT_DS_LossNorm_Boundary/analysis/t1_boundary_training/T1_FINDINGS.md)。

## 9. LossNorm_Channel：D0、D1-A/B 与 D2 E3 交互

### 9.1 D0 完整性与读取隔离

核对 LA/Pancreas 各自 iter15000 同 checkpoint 的 Student/Teacher、211 个状态键、shape、SHA、划分和特征接口。发现原 loader 会读取 U label，新诊断改用 image-only 路径。工程通过，不能算新分割方法；独立模型之间不按通道编号对齐。

来源：[D0](MT_DS_LossNorm_Channel/analysis/channel_interaction/D0_integrity/FINDINGS.md)。

### 9.2 D1-A：双数据集 frozen eval 与 train mini 梯度诊断

**做法**：同一参数坐标比较 L/U 的四头独立损失与聚合 LossNorm；先 eval，再真实 2L+2U train-mode mini；不更新参数，保护 BN/RNG。

**结果**：LA D1 有 4/16 通道的均值区间为负；Pancreas 为 0/16。Pancreas 监督 D1 跨病例 cosine 中位数 **.009**，LA 约 .930。两者 E3 的 D2/D1 细头方向都比 D4/D1 更一致，但强度不同。

**判断**：负方向存在且依赖数据集/状态，不支持固定负通道迁移规则；train mini 不等于连续训练轨迹。

来源：[D1-A 跨数据集](MT_DS_LossNorm_Channel/analysis/channel_interaction/D1_gradient_diagnosis/CROSS_DATASET_REPORT.md)。

### 9.3 D1-B：同图反事实与真实训练动态

**做法**：先在已有状态上反事实比较 raw 与 LossNorm 的即时梯度，再用键控数据、相同初始状态重训 MT_DS raw 与 LossNorm，各 LA/Pancreas 共四组，真实 15000 SGD/EMA 更新。

| 数据集 | raw best | LossNorm best | raw 终点在线 | LossNorm 终点在线 | raw / LN 末 10 次均值 |
| --- | ---: | ---: | ---: | ---: | --- |
| LA | 86.53 | 90.86 | 83.49 | 90.66 | 84.46 / 90.67 |
| Pancreas | 78.33 | 82.31 | 77.23 | 80.18 | 77.02 / 80.71 |

**机制线索**：原 U 梯度已包含 .3 后，raw U/L 范数比约 **.015–.101**；同状态 LossNorm 后约 **.587–8.036**。在损失大于 epsilon 的单 batch 中，有效梯度等价于 `∇(log S+.3 log U)`。它同时重加权 S/U，不能把全部收益唯一解释为 U 放大，也不能称为梯度等量化。

E3 粗细头相对结构有重复性，但固定负通道不稳定，梯度负比例对未来 1000 步表现没有建立可靠预测。LA 的负比例随 LN 下降、Pancreas 可上升，性能收益不等于冲突减少。

来源：[D1-B 详细复核](MT_DS_LossNorm_Channel/analysis/channel_interaction/D1_training_dynamics/DETAILED_REVIEW.md)。

### 9.4 D2：E3 L→U 凸组合，none/random/gradient

**问题**：参数通道梯度关系能否选出更适合跨病例混合的特征。

**做法**：在 LossNorm 底座，从第 2001 步对 U-E3 的 16/64 通道做：

```text
F'_U[i,c] = F_U[i,c] + .1 m[c] (stopgrad(F_L[i,c]) − F_U[i,c])
s[c] = cos(gL[c],gU[c]) · 2||gL[c]||||gU[c]|| / (||gL[c]||²+||gU[c]||²)
```

Gradient 取最高 16，Random 从同有效池随机取 16，None 不交互；L_i 与 U_i 按 batch 槽位配对，无空间语义配准。参考图与主训练 RNG/BN 隔离。两数据集、seed42、六个 15000 步 run；None 精确重现 D1-B LossNorm，因此**不是一份独立随机复现证据**。

| 数据集 | 条件 | best Dice | 15000 在线 Dice | 末 10 次均值 |
| --- | --- | ---: | ---: | ---: |
| LA | None | 90.865 | 90.659 | 90.669 |
| LA | Random | 90.901 | 90.697 | 90.732 |
| LA | Gradient | 90.946 | 90.490 | 90.605 |
| Pancreas | None | **82.305** | 80.176 | **80.705** |
| Pancreas | Random | 81.335 | 81.335 | 74.573 |
| Pancreas | Gradient | 81.102 | 80.474 | 80.072 |

**实际干预**：扰动约 6%；Gradient 的所选余弦确实更高，但多数当前 U-MSE 反而升高，LA/Pancreas 的 mixed/reference 中位数约 1.037/1.020。评分坐标是参数梯度，操作坐标是跨病例特征，没有自动蕴含可迁移语义。

**不稳定性**：Random-LA 在 10800 步降至 **70.08**；Random-Pancreas 在 13800 步降至 **24.88**，7/20 例 Dice=0，随后恢复。不能仅看较好终点掩盖瞬时失败。

**状态说明**：六组到达 15000 步，原进程 exit1 是终态 `exit_code` 重复参数构造错误，经独立完成核验恢复状态，未重训；不能把 exit1 写成训练未完成。

**判断**：Gradient 相对 Random/None 没有跨数据集稳定优势。当前直接混合算子未通过，不推导所有动态梯度评分都无效。

来源：[D2 设计](MT_DS_LossNorm_Channel/analysis/channel_interaction/D2_E3_LU_interaction/DESIGN.md)、[最终分析](MT_DS_LossNorm_Channel/analysis/channel_interaction/D2_E3_LU_interaction/D2_RESULT_ANALYSIS.md)。

## 10. Boundary_exp/MT_DS：边界监督与 E2→D3 skip 交互

这一整条线以**不带 LossNorm 的 MSE-MT_DS** 为底座，seed42；每个条件均配套 LA10/Pancreas10、随机初始化到 15000 步。不能把收益归到 PL 或 LossNorm。

### 10.1 各方案如何设计

| 条件 | 具体设计与对照目的 |
| --- | --- |
| A1 窄带 CE .1/.03 | 完整 L 体积预计算 2 voxel 欧氏内外窄带，随图像裁剪/增强；half/full 分割头内外各平衡 CE，面积池化保持细网格质量。不新增预测头；2000 warmup+2000 ramp |
| 独立边界头 .03 | half+full 另加边界分类头，BCE+Dice，和分割输出上的窄带 CE 分开；同样 warmup/ramp |
| E4 legacy .03 | 当前 MSE 骨干 E4 接旧 probe，balanced BCE+Dice，**第 1 步起** λ=.03 |
| D3 单 half 头 .015 | D3（此项目指 half/32 通道）边界头，GT 双侧 union 面积下采样，加权 BCE+Dice；2000+2000 调度；记录 E2 skip 贡献 |
| M0 只读出 | 与 D3 头相同，但训练头时输入 detach，辅助梯度不更新骨干；检验边界可读出与边界监督收益是否不同 |
| D3 L→U v1 R/B | D3 联合边界监督底座；E2→D3 skip 选 4/32，R 随机、B 取 L 边界有符号贡献；L 内外两原型经 query/key/value/output 注入 U 伪边界×软置信度；4000 后 1000 ramp |
| D3 v2 R4/B4/R8/B8 | 保留 v1 结构，按**实际** rho=||r||/||F_U·M|| 定标至 1%，去掉 sqrt(k/C) 参照；共享至少 8 个正分的供体资格，分别比较随机/边界、4/8 通道 |

所有额外交互解码隔离真实 BN/RNG；Teacher 干净，推理不需要 donor。v1/v2 活跃时 clean/interacted 的 MSE 各一半，总系数 .3，不额外叠大总系数。

### 10.2 正式结果总表

“末 15 次”是本次按原 JSONL 重算；与别处末 5 次不是同一统计。

| 条件 | LA best | LA 末 15 次 | Pancreas best | Pancreas 末 15 次 |
| --- | ---: | ---: | ---: | ---: |
| MT_DS / M0 | **87.75** | **86.81** | 77.94 | 77.27 |
| A1 CE .1 | 87.32* | 86.54* | 77.49 | 76.15 |
| A1 CE .03 | 87.10 | 86.57 | 76.24 | 75.30 |
| 独立边界头 .03 | 87.20 | 86.64 | 77.58 | 76.36 |
| E4 legacy .03 | 87.18 | 85.72 | **79.02** | **78.46** |
| D3 half .015 | 87.49 | 86.56 | 77.91 | 77.26 |
| D3 L→U v1 Random | 87.31 | 86.56 | 77.79† | 76.24† |
| D3 L→U v1 Boundary | 87.33 | 86.52 | 77.68 | 76.39 |
| D3 v2 R4 | 87.38 | 86.59 | 77.39 | 75.43 |
| D3 v2 B4 | 87.31 | 86.58 | 77.10 | 75.83 |
| D3 v2 R8 | 87.65 | 86.49 | 78.42 | 75.36 |
| D3 v2 B8 | 87.10 | 86.34 | 77.31 | 75.78 |

\* A1 .1/LA 缺第 15000 步验证与最终复测；只能引用已有 best 和截至 14800 的窗口，不能标成完整最终测试。† Random-v1/Pancreas 从 4000 步恢复后，病例 ID 已确认与对照不再配对。

### 10.3 这一系列真正回答了什么

- **边界监督**：A1/独立头/D3 没有整体收益；E4 在 Pancreas 有 best +1.08、末 15 次约 +1.19 的正信号，后期 14/15 点高于基线，但 LA best −.57、末段 −1.09。后来在 PL 上做了 3 seed C1，仍未通过，见 §14。
- **M0**：两个数据集全部 72 次四指标与原 MT_DS 完全一致，说明 detach 读出可学习且不影响分割。这验证的是分析工具，不是新性能方法。
- **v1 检验力不足**：实际残差仅参考范数约 **0.04%–0.05%**，投影梯度约 1e-7；配置的 α=.1 只是上限，并未强制达到。非零注入不等于有足够学习信号。
- **v2 补上实际幅度**：八组都通过 6000 步技术门槛并到 15000；门槛检查入口幅度/内容响应/任务更新/状态，不使用 test Dice 来挑是否放行。
- **v2 选择价值**：在两个数据集、两种 K 的 best 对比中，Random 均不低于 Boundary。Pancreas 的 B 末段略高于对应 R，但四组均低于无交互 D3 约 1.4–1.9 pp，没有支持边界选择优势。v2 同时改变幅度与供体资格，不能把 v2−v1 全归因于幅度。

来源：[A1 实现](Boundary_exp/MT_DS/docs/a1_implementation.md)、[边界结果](Boundary_exp/MT_DS/docs/boundary_results_review_2026-10-28.md)、[E4/D3](Boundary_exp/MT_DS/docs/e4_d3_results_review_2026-10-29.md)、[v1 设计](Boundary_exp/MT_DS/docs/D3_stage2_launch_2026-10-29.md)、[v1 分析](Boundary_exp/MT_DS/docs/d3_stage2_results_review_2026-10-30.md)、[v2 实现](Boundary_exp/MT_DS/docs/D3_v2_launch_2026-11-02.md)、[八组完成表](Boundary_exp/MT_DS/Results/D3_v2_comparison/summary.md)。

## 11. PlanA_BCCP：先检验通道边界贡献，再尝试随机扰动

方案 A 在 MT_DS 与 LossNorm 两个基线上逐步执行，于 **2026-11-04 归档**。不要与 `Exp_BCCP/MT_DS_DICE` 后来的 PL 路线混为一谈。

### 11.1 Step1：只观测 CBC，不干预

在 D3(/4)、D2(/2) tap 计算 `ψ_c=mean_x(∂L/∂F_c(x)·F_c(x))`，ψ<0 表示局部增益有助下降。L 用 GT 边界内/外 CE，U 用 Teacher 伪边界×置信度的 MSE；L1 归一化后 EMA，观测跨时间稳定性、边界/区域夹角与跨流相关。

两数据集、两个基线均做完整训练期观测；Step1 关闭在线验证。L 分数较稳定，U-MSE 的方向受 Student 在 Teacher 上下的偏差影响，近似噪声，L/U 一致性接近随机。观测本身不改优化目标；MT_DS 的训练轨迹可与基线对齐，LossNorm/GPU 的复现仍存在非确定性。

### 11.2 Step1b：U 探针换为硬伪标签 CE，并加 oracle

保持优化目标不变，仅把观测 U 目标换成 CE，另读取隐藏 GT 写 oracle 日志。LA 早期粗头使用 avg-pool 软目标，Pancreas 改为训练一致的 nearest；这是测量口径差异。

LA 后期：U 分数 500 步稳定性 .96–.99；ρ(U伪, U真) **.48–.83**，ρ(L, U真) .85–.89；控制 L 后，U伪 对 U真偏相关约 −.14～.12。伪带 IoU .57–.63，带内置信度 .95–.97。有标签带外 CE 很小，表明 L 的区域任务已被充分拟合。

**重要修正**：上述“L 与 oracle 高相关”和“边界≈区域”后来被 Step1c 证明主要受增益方向/软目标影响，不能继续当作可迁移结论。Pancreas 两基线的 L/U 谁更能预测 oracle 甚至相反，不支持跨数据集外推。

### 11.3 Step1c：去掉增益方向，检查剩余边界信息是否可迁移

并列 full（只最终头）、hard（训练一致的 nearest）、闭式 K 探针；把边界和区域 ψ 都投影到增益方向的正交补，再测残差。预定要求同一 tap 同时满足：oracle 可分且可靠；L 残差拆半≥.7、与 oracle≥.5 且达到噪声上限的 .8。

实际完成 **LA 上两个基线**。Full-oracle 去增益后可分：`1−cos²=.72–.97`、剩余范数 .45–.69、拆半 .78–.87；但 L 残差拆半 **−.31～.56**，与 oracle 残差相关 **−.51～.21**，判据(ii)全部失败。Hard-D2 增益占比可达 .97；去掉共享增益后原“迁移”信号消失。

**决策**：按预设必要条件失败停止，未把 Step1c 补成双数据集有效证明；不能写成“两数据集 Step1c 均已通过/均已完成”。

### 11.4 Step2：随机 D2 通道丢弃与 p=0 对照

这里实际检验的是通用特征扰动，并未实现一个通过 Step1c 选择的“边界通道”算法。U-D2 随机丢弃 p=.5 后重跑尾部，增加权重 1 的一致性分支；p=0 也重跑同一尾部并加相同分支，以区分丢弃与额外一致性。

| 数据集 / 底座 | 原基线 best | p=.5 best | p=0 best | 原基线 / p=.5 / p=0 末 5 次 |
| --- | ---: | ---: | ---: | --- |
| LA / MT_DS | 87.75 | 88.22 | 未做 | 86.81 / 87.85 / — |
| LA / LossNorm | 91.12 | 91.04 | 未做 | 90.89 / 90.54 / — |
| Pancreas / MT_DS | 77.94 | 78.64 | **79.19** | 77.37 / 77.74 / 78.79 |
| Pancreas / LossNorm | 81.54 | 82.17 | 81.57 | 79.52 / 80.97 / **81.28** |

**判断**：p=.5 对旧基线的小增益不能归因于丢通道；MT_DS/Pancreas 中 p=0 更好，LossNorm 的 best/末段排序也不统一。两个数据集没有建立随机通道丢弃优于不丢弃的结论；LA 缺 p=0，对该因果问题不能下完整判断。方案按判据停止并保留所有中间记录。

来源：[归档 README](Exp_BCCP/PlanA_BCCP/README.md)、[Step1](Exp_BCCP/PlanA_BCCP/summary/step1.md)、[Step1b](Exp_BCCP/PlanA_BCCP/summary/step1b.md)、[Step1c](Exp_BCCP/PlanA_BCCP/summary/step1c.md)、[Step2](Exp_BCCP/PlanA_BCCP/summary/step2.md)。

## 12. PL 基线的训练期诊断与 V1 交叉注意力探针

### 12.1 V0：Student 学到了谁的边界

不改训练，只在已有图上做 autograd.grad 与隐藏 GT 诊断，主要看第 6000–15000 步的中位数，三 seed 一致：

| 诊断量 | LA | Pancreas | 含义 |
| --- | --- | --- | --- |
| 伪边界带与 GT 带 IoU | .58–.61 | .57–.60 | 伪边界不等于真实边界 |
| Student 在 GT 带内对伪标签 CE | 约 .078 | 约 .10 | Student 很容易拟合 Teacher |
| 同位置对隐藏 GT 的 CE | 1.40–1.55 | 1.26–1.35 | 拟合伪标签没有自动修复真实错误 |
| Teacher 在 GT 带内错误率 | .21–.22 | 约 .21 | 边界监督目标存在明显噪声 |
| 上述错误中置信度>.95 的比例 | .71–.73 | .67–.72 | 高置信度不保证正确 |

这些结果是确认偏差的证据线索，不是已经分离所有原因的因果结论。训练期 patch 诊断与后面的整例 Teacher 解剖采样不同，数值接近但不要求完全一致。

### 12.2 V1：按距离桶做 L←U 交叉注意力，只观测

**问题**：将 U 特征检索给 L 是否能减少错误污染；反向读出是否能修正 U 的高置信伪标签错误。

**做法**：D2=`x7_up`、32 通道、1/2 分辨率。L query 按 GT 带符号距离 d∈{±1,±2,±3} 分桶，U key 按 Teacher 伪距离分桶。比较 signed/unsigned/band/none mask，G=1/4，τ=.05/.1/.2 和 uniform。记录污染、swap、新标签纠正/误伤、oracle 梯度方向及尾部输出敏感性。**不把该注意力作为实际优化/推理模块**。LA/Pancreas、seed42，各完整 15000 步。

| 预定检验 | LA | Pancreas | 判定 |
| --- | --- | --- | --- |
| Signed τ*=.05 的 swap，要求≥.1 | .039 | .043 | 均失败 |
| Unsigned τ*=.05 的 swap，要求≥.1 | .040 | .045 | 均失败 |
| Reverse correction_mass > harm_mass | .0058 < .0067 | .0081 < .0120 | 均失败 |
| 高置信错误 correction_rate，要求≥.5 | .0046 | .0093 | 均失败 |
| Unsigned 错误位置的 cos(U→L目标, oracle) | .616 | .817 | 方向为正，但不足以改变前述失败 |

L/U 同桶均值特征 cosine **.984–.998**，U 按伪/真桶分组的均值特征 cosine .992–1.000；检索到的 key 与 query 已高度相似，新信息很小。

**判断**：两个数据集 forward/reverse 都不通过，停止，不进入 V2。方向更接近 oracle 不代表纠正量足够。

**本次补充只读核对**：V1 与 V0 seed42 的两组 CSV 各 1501 行，Dice 项、梯度范数、学习率与权重全部相同，72 次验证的 Dice/JC/HD95/ASD 全部相同；CE 派生标量最大差约 1.19e-7，不能把它写为所有 loss 列逐 bit 一致。这里仅重比现有日志，没有运行完整 checkpoint 轨迹验收。

来源：[V1 设计及判据](Exp_BCCP/MT_DS_DICE/README.md)、[V1 报告](Exp_BCCP/MT_DS_DICE/summary/V1.md)、[本次日志核对](实验汇总附件_2026-11-13/v1_readonly_comparison.json)。

## 13. Teacher 离线研究：错误解剖与 T0 推理方式

### 13.1 边界误差解剖：设计与代码口径

使用六个 V0 **第 15000 步 Teacher**，在每个 run 的 U 训练病例（LA72/Pancreas56）上推理，隐藏 GT 只作评价。主要推理模拟训练：train-mode BN+Dropout、tile+partner、随机网格、每个体素只保留一次 tile 输出；另有 eval 滑窗参考。

距离是到另一类别的带符号 Chebyshev 距离，背景正、前景负。分类为：

- **block**：代码用 `max(|d_GT|,|d_pseudo|)>3` 的错误作种子，再沿同类 FP/FN 错误扩张 3 步；因此是**至少一个距离超过 3**。历史文字和代码注释写成“距两边界都超过 3”，与实际 `maximum` 不一致。本文按真实代码解释原统计，没有改代码重跑。
- **shift**：其余错误中，17³ 局部窗口至少 20 个错误，且 FP/FN 某一方≥70%。
- **jitter**：剩余错误。

每类的 ΔDice 是“仅将该类错误改回 GT”的提升，再以三类 ΔDice 之和归一化为 share；这是反事实修正贡献，不是直接的错误体素比例，也不是严格可加的总 Dice 损失分解。

### 13.2 解剖结果

| 指标 | LA，3 seed | Pancreas，3 seed |
| --- | ---: | ---: |
| train-mode 伪标签 Dice | 89.17 ± .43 | **72.61 ± 1.18** |
| eval 滑窗参考 Dice | 89.06 ± .36 | 77.51 ± 1.39 |
| block / shift / jitter 的 ΔDice share | .515 / .408 / .077 | .658 / .218 / .125 |
| 过分割病例比例 | .639 | **.792** |
| shift 方向一致性 | .565 | .686 |
| 伪边界距离≤6 可覆盖的 ΔDice 比例 | .941 | .954 |
| 每 run 最优单一阈值的 oracle 增益 | +.13 pp | +.95 pp |
| 每病例单独最优阈值的 oracle 增益 | +.67 pp | +1.91 pp |
| GT 带内错误中置信度>.95 比例 | .750 | .695 |

Pancreas 在伪层 1/2/3 的错误中，FP 约占 **.756/.788/.794**。但不能由此认定统一上调阈值会有效：shift 不是主类，方向也没有达到预定 .7 一致性门槛。

### 13.3 哪个信号能识别高置信错误

仅取置信度>.95 的体素，在伪距离层 1/2/3 内分别计算错误 AUROC，再按错误数加权。避免把“离边界近所以容易错”误当信号本身有效。

| 信号 | LA 加权 AUROC | Pancreas 加权 AUROC |
| --- | ---: | ---: |
| 熵/置信度排序 | .603 ± .023 | .707 ± .042 |
| 四尺度 DS 不一致 | .575 ± .020 | .686 ± .028 |
| flip_eval：eval，8 种翻转 | **.711 ± .013** | **.811 ± .021** |
| tta_train：train，8 种翻转且换网格/partner/Dropout | **.709 ± .009** | **.802 ± .021** |

按预设绝对 A≥.70、非熵信号还需比熵高≥.05，flip/TTA 在两数据集通过；Pancreas 熵本身达到绝对门槛。LA 的通过余量仅约 .01；不能把熵说成毫无信息，也不能把较高 AUROC 当成可靠性加权已经提高 Student。

**解释限制**：block 占比依赖代码定义，LA .515 也仅略超 .5。旧报告“block 主导→必须新形状/位置信息”只是预设解释；T0 随后表明随机推理也能制造相当部分此类错误。不能单靠分类结果认定 Teacher 缺少结构知识。

来源：[原解剖报告](Exp_BCCP/MT_DS_DICE/summary/anatomy.md)、[真实分类代码](Exp_BCCP/MT_DS_DICE/scripts/anatomy.py)。

### 13.4 T0：把 BN、Dropout、重复预测和重叠平均拆开

**做法**：仍使用六个 V0 终点 Teacher、U 病例与隐藏 GT，冻结，不重训。P0/P2 在首个病例核对 Dropout 掩码一致；P4 与原 eval 滑窗按病例复现。P0 是新随机采样，所以 LA89.33/Pancreas73.18 与解剖89.17/72.61略不同，不能相减充当 T0 收益。

| 模式 | BN / Dropout / 聚合 | LA Dice | ΔLA vs P0 | Pancreas Dice | ΔPancreas vs P0 |
| --- | --- | ---: | ---: | ---: | ---: |
| P0 | batch BN，Dropout 开，tile+partner | 89.33 ± .49 | — | 73.18 ± 1.01 | — |
| P1 | 同 P0，仅 Teacher Dropout 关 | 89.46 ± .45 | +.13 | 74.58 ± .92 | **+1.40** |
| P2 | running BN，Dropout 开，单 tile | 88.61 ± .34 | −.72 | 73.91 ± 1.20 | +.73 |
| P3 | running BN，Dropout 关，单 tile | 88.76 ± .19 | −.58 | 75.10 ± .94 | +1.92 |
| P4 | eval 滑窗，重叠概率平均 | 89.06 ± .36 | −.28 | 77.51 ± 1.39 | +4.33 |
| P5 | P0 重复 8 次，换 partner/Dropout，logit 平均 | 90.25 ± .26 | +.91 | 76.78 ± .70 | **+3.60** |
| P6 | train-mode 滑窗，重叠概率平均 | 90.38 ± .30 | +1.05 | 78.28 ± 1.04 | **+5.10** |

Pancreas P1/P3/P4/P5/P6 的病例配对增益区间分别为 [.47,2.33]、[.76,3.08]、[3.09,5.57]、[2.45,4.75]、[3.89,6.31]；P2 区间跨 0。P0 HD95约32.61，P4/P5/P6约16.53/19.13/20.58，主要减少成片 FP。

**按当时预设规则**：P3 增益1.92未达到“推理方式是主因”的≥3门槛；P5 表明随机预测平均值得检验；P4−P3=2.41支持重叠平均有贡献。

**不能越界的推论**：P2 同时改变 batch 组成，P5 还换 partner，因此包含 BN batch 统计平均；不是纯 Dropout 次数消融。T0 的“最小候选是只关 Dropout”只是离线候选，最新训练 A1 已给出反向证据，见下一节。

来源：[T0 报告](Exp_BCCP/MT_DS_DICE/summary/T0.md)。

## 14. C1 编码器 probe：在当前 PL 上做 3 seed 确认

### 14.1 设计

从 V0 独立复制，比较 E4 与 E3 上的旧 probe：

```text
Probe = Conv3(C,32,no bias) → BN → ReLU → Conv1(32,1)
E4：x4，C=128，1/8；E3：x3，C=64，1/4
L_b = batch-balanced BCE + soft Dice
target = 原图 3³ 邻域 max != min 的 GT 边界
L_total = V0 + .03 L_b；边界损失第 1 步开启
```

只用 L 特征训练 probe；推理保留纯 VNetDS。两层都 λ=.03，不按数据集后验调权重。E4/E3 × LA/Pancreas × seed42/500/1337，共12个新run，配对6个V0；全部15000步。probe 初始化隔离 RNG，none 路径做关闭功能回归。

**启动前判据**：只有某层在**两个数据集**的 3 seed 平均 best nms0 Dice 均超过 V0 **>.4 pp**，且逐病例配对差值区间不跨 0，才算帮助；否则停止编码器 probe 路线。另参考末 5 次，不事后挑指标。

### 14.2 重算后的完整主结果

| 数据集 / 条件 | test nms0 Dice（3 seed） | Δvs V0 | HD95 | ASD | 末 5 次 Dice |
| --- | ---: | ---: | ---: | ---: | ---: |
| LA / V0 | 89.38 ± .20 | — | 9.07 ± 1.62 | 2.27 ± .56 | 88.65 ± .61 |
| LA / E4 | **89.65 ± .03** | +.27 | 7.34 ± .18 | 1.98 ± .16 | 89.28 ± .18 |
| LA / E3 | 89.08 ± .37 | −.30 | 8.59 ± .93 | 2.06 ± .27 | **86.91 ± 1.29** |
| Pancreas / V0 | 80.64 ± .16 | — | 5.98 ± .05 | 1.73 ± .25 | 78.92 ± .78 |
| Pancreas / E4 | 80.47 ± .13 | −.16 | 6.14 ± .13 | 1.73 ± .12 | 79.26 ± .78 |
| Pancreas / E3 | 80.68 ± .21 | +.05 | 6.38 ± .13 | 1.94 ± .30 | 78.07 ± 1.56 |

| 配对比较 | 先每病例平均3seed后的 Dice 差 | 病例95% t区间 | 判据 |
| --- | ---: | --- | --- |
| E4−V0，LA | +.27 | [−.07,+.62] | 不通过 |
| E4−V0，Pancreas | −.16 | [−.83,+.50] | 不通过 |
| E3−V0，LA | −.30 | [−.97,+.37] | 不通过 |
| E3−V0，Pancreas | +.05 | [−.50,+.60] | 不通过 |

病例区间是20个病例差值、df19的95% t区间。判据只预写“不跨0”，具体算法是写日志时确定；它不是预注册完整统计方案。不能把3seed×20病例当60次独立训练。

### 14.3 机制观测与最终决策

E4/LA 三个 seed 的 best 都有小正差，但没有过门槛且 Pancreas 反向；nms1 的 LA 平均增量仅+.14。E3/LA 的末5次配对差三seed全负，均值 **−1.74 pp**；best 选模掩盖了部分后期退化。

第6000–15000步辅助/监督梯度比：E4约 **.15/.17（LA/Pancreas）**，E3约 **.57/.36**。同λ并不等强，E3的边界损失更低却没有更好分割。较强浅层梯度导致退化是未验证机制假设，不是已完成归因。

Teacher 高置信边界错误、伪带 IoU 等与 V0 接近，没有实质修复伪标签噪声。按预定判据 **E4/E3 都停止，不继续调 λ 或层级**。

本次重新读取18个run的原始JSON/JSONL，核验best选择、每run20病例均值与72次验证；数值与Excel一致。

来源：[C1 设计](Exp_E4Probe/MT_DS_PL_C1/README.md)、[11-12正式复核](Exp_E4Probe/MT_DS_PL_C1/实验日志/2026-11-12.md)、[现有Excel](Exp_E4Probe/实验结果汇总_2026-11-12.xlsx)、[本次重算](实验汇总附件_2026-11-13/c1_multiseed.csv)。

## 15. 最新正式训练：Teacher 去噪 A0/A1/A2

### 15.1 已完成的范围与 provenance

独立项目 `Exp_TeacherDenoise/MT_DS_PL_TD`，`teacher-denoise-v1`，commit **`838806100c936810e94e13d160dda30080b4b647`**。只做 seed42、三组×两数据集，六个15000步任务；正式清单创建于11-12 19:09，最后任务于 **11-13 03:10:58** 结束，汇总于03:11生成，六组exit0。

整理开始时，`TASK_STATE.md` 还是启动期“未完成”快照；整理期间该文件与协议README已更新为完成状态，并新增本轮[独立总结](Exp_TeacherDenoise/README.md)。本文已重新读取并核对更新，以实际manifest、训练CSV和正式metrics为准。`Results_TDSmoke` 六个3步完整patch短跑只证明工程运行，不能当正式结果。seed500/1337未执行。

### 15.2 三组到底改变了什么

| 组 | Teacher Dropout | Teacher BN | 次数/聚合 | 目的 |
| --- | --- | --- | --- | --- |
| A0 | train，p=.5 | train，当前U-batch统计 | 单次，各尺度logits | 同轮匹配对照 |
| A1 | **仅Dropout模块临时关闭** | 与A0相同，仍train | 单次，各尺度logits | 检验T0离线P1能否转为训练收益 |
| A2 | train，p=.5，独立掩码 | 每次train，但最终只保留第一次前向后的buffers | **同一U-batch四次，各尺度分别FP32 logits算术平均后argmax** | 固定batch下MC去噪 |

三组都保持V0四尺度CE+Dice、前2000步只监督、2001起 .3PL、SGD/EMA/batch/patch与名单；warmup也执行各自Teacher策略。没有新增翻转、换partner、噪声、LossNorm、MSE、边界头、置信度加权或L↔U交互。

**RNG控制**：三组统一 `isolated_v1`。每个Teacher采样由 `BLAKE2b("td-v1:{seed}:{zero_based_iteration}:{mc_index}")` 生成种子，在fork_rng中局部使用，再恢复外部CPU/当前CUDA RNG；种子不含组名，A0与A2第一次采样可在相同权重/输入下对齐。Teacher次数和关闭Dropout不会消耗Student/DataLoader外部随机流。

因此，新A0必须重训，**与历史共享RNG的V0不承诺相同训练轨迹**。A2仍是四次固定batch，不是T0的八次换partner平均；两者不能等同。

### 15.3 正式成绩：best、固定终点与末段同时看

主指标nms0。终点确实先保存15000步Student再测，与加载best后的结果分开保存。

| 组 / 数据集 | best Dice@步 | best HD95 / ASD | 固定15000 Dice | 末5次Dice | Δbest vs A0 | Δ固定终点 | Δ末5次 |
| --- | --- | --- | ---: | ---: | ---: | ---: | ---: |
| A0 / LA | 89.29@8800 | 7.31 / 1.81 | 89.11 | 88.83 | — | — | — |
| A1 / LA | 87.30@4800 | 8.99 / 2.49 | **65.48** | **69.39** | **−1.99** | **−23.63** | **−19.43** |
| A2 / LA | 89.11@14600 | 7.30 / 1.93 | 88.90 | 88.70 | −.19 | −.21 | −.12 |
| A0 / Pancreas | 80.28@7000 | 6.48 / 1.62 | 75.68 | 77.82 | — | — | — |
| A1 / Pancreas | 78.29@4600 | 9.39 / 2.75 | **45.20** | **46.86** | **−1.99** | **−30.48** | **−30.96** |
| A2 / Pancreas | 80.01@13400 | 8.32 / 2.01 | **79.79** | **79.35** | **−.27** | **+4.11** | **+1.52** |

nms1的best：A0/A1/A2，LA=89.32/87.38/89.13，Pancreas=79.82/78.12/79.82；终点分别LA=89.16/65.68/88.92、Pancreas=74.48/47.43/79.82。各组best/final都没有空预测，不是空预测处理把A1成绩压低。

### 15.4 按启动前筛选规则，结论是什么

预定候选条件：相对**同轮A0**，Pancreas≥+.5 pp、LA≥−.3 pp；best、固定终点、末5次分别应用同一门槛，三者不一致记“不确定”。单seed只作筛选。

| 候选 | best 门槛 | 固定终点门槛 | 末5次门槛 | 最终判断 |
| --- | --- | --- | --- | --- |
| A1 | 不通过 | 不通过 | 不通过 | **不通过，不直接补seed** |
| A2 | 不通过 | 通过 | 通过 | **不确定，不能宣布有效** |

A2可能减轻Pancreas后期回落，但A0终点本身偏低，只有单seed；同时A2的best HD95从A0的6.48变为8.32，区域/表面指标也有权衡。不能只看终点+4.11把它写成整体提升。**A2也不是全程稳定：LA在6400步曾降至56.11%，随后恢复。**

### 15.5 本次补充重算的训练期诊断

取各run第6000–15000步 `diagnostics.csv` 中位数，排除非有限值，不做额外模型推理：

| 组 / 数据集 | 伪带IoU | Teacher GT带错误率 | 错误中conf>.95 | Student对伪标签CE | Student对隐藏GT CE | 有效PL/监督梯度比 b3 / b7 |
| --- | ---: | ---: | ---: | ---: | ---: | --- |
| A0 / LA | .6024 | .2150 | .7267 | .0767 | 1.4432 | .4083 / .3373 |
| A1 / LA | .4633 | .2588 | .7511 | .0936 | 1.5777 | .7329 / .5142 |
| A2 / LA | .6028 | .2155 | .7681 | .0682 | 1.5260 | .3757 / .3701 |
| A0 / Pancreas | .5723 | .2121 | .7609 | .0998 | 1.2181 | .5809 / .6364 |
| A1 / Pancreas | .4603 | .2259 | .7831 | .0847 | 1.2471 | .6445 / .6181 |
| A2 / Pancreas | .5878 | .2070 | .7970 | .0779 | 1.3181 | .5168 / .5550 |

**事实**：A1两数据集伪带IoU更低；A2/Pancreas错误率略低但剩余错误更高置信，Student对伪标签CE更低。高置信错误没有被简单平均消除。各组Teacher已沿不同轨迹训练，不能把组间差值当成同一权重下MC操作的纯推理效应。只凭中位数不能解释整个退化时序，GT诊断仍不参与训练。

另在更晚的 **[12000,15000]** 窗口重算，A1的`cos_pl_true_b3/b7`为LA **−.1916/−.0323**、Pancreas **−.2282/−.2060**；A0对应+.0593/+.0518和+.1780/+.2274。A1伪标签目标与隐藏真值目标在这些参数探针上的后期方向发生冲突，与错误反馈解释相容，但不能唯一归因；它不是全网络或逐步SGD更新的因果证明。

**待验证机制**：关闭Teacher Dropout可能改变Student–Teacher扰动关系、反馈和优化平衡；A2可能主要改善稳定性。现有数据没有独立操纵这些机制，不能把其中一个当成已确定原因。尤其是T0固定Teacher的单步标签变好，与A1长期训练反馈是不同问题。

### 15.6 资源与工程事实

LA峰值allocated约5720–5756 MiB，Pancreas约5076–5107 MiB。实际进程耗时A0/A1/A2：LA约3.83/3.36/2.10小时，Pancreas6.43/5.99/5.27小时。它们运行在不同负载的共享GPU，**不能从A2墙钟更短推出四次Teacher更省计算**。

CPU/CUDA模式、四尺度均值、BN只提交一次、RNG隔离、异常回滚与队列槽位回收均有验收记录；多worker恢复仍不保证逐batch位级一致。工程通过与方法筛选结论分别报告。

来源：[本轮协议](Exp_TeacherDenoise/MT_DS_PL_TD/README.md)、[正式manifest](Exp_TeacherDenoise/MT_DS_PL_TD/Results_TeacherDenoise/launch_logs/20261112_190941_232082/manifest.json)、[自动报告](Exp_TeacherDenoise/MT_DS_PL_TD/Results_TeacherDenoise/summary/comparison.md)、[新增独立总结](Exp_TeacherDenoise/README.md)、[本次重算的主指标](实验汇总附件_2026-11-13/teacher_denoise.csv)、[诊断中位数](实验汇总附件_2026-11-13/teacher_diagnostics.csv)。

## 16. 现有证据、已纠正的结论与尚未做过的实验

### 16.1 可以保留的事实

1. LossNorm在当前MSE配方下改变了有效损失平衡，LA/Pancreas有数个百分点收益，受控复跑重现；BraTS为负，泛化范围有限。
2. BFAStrong组合在其原生BCSI底座上的六种单seed对照均为正；组成贡献尚未拆开。
3. 当前PL基线的3seed数值、Teacher高置信边界错误、flip/TTA错误排序与T0离线推理效应，均有可追溯结果。
4. 多种通道评分没有相对随机/打乱建立稳定附加价值。不要把“重要通道”“能读出边界”“可安全迁移”视为同义。
5. best会掩盖后期退化。D2随机瞬时失败、C1-E3/LA末段下降、Teacher-A1崩落都说明要保留完整曲线。
6. 最新训练证据已经否定本轮“直接关闭Teacher Dropout即可获得训练收益”；MC4的稳定性信号仍不确定。

### 16.2 应停止沿用的旧表述

| 旧表述 | 当前应如何表述 |
| --- | --- |
| Teacher去噪仍在跑 | 六组完成，A1失败，A2不确定；TASK_STATE在本次整理期间已更新 |
| V1仍在跑，尚无判据 | 两数据集forward/reverse均失败，未进入V2 |
| E4编码器probe在Pancreas有收益，值得继续调 | 那是MSE单seed；PL的3seed C1均未过预定门槛，已停止 |
| W003移植结果证明transfer有害 | 原始轨迹退化，但受控joint对照未重现该方向；存在调用顺序/RNG/BN混杂 |
| Step1b说明L→U边界残差可迁移 | Step1c去增益后必要条件失败，原相关受测量口径影响 |
| 旧Pancreas消融可以用于调λ/选方法 | 基线自身崩溃，不能用作正常方法比较 |
| A2/B2/C只做过smoke | 正式30k日志存在并完成；实现期README状态过时 |
| 解剖block严格表示同时远离两边界 | 真实代码用max，至少一个距离超3；分类解释需遵循代码 |
| 离线伪标签更准就会让Student更好 | A1提供了直接反例；长期训练反馈需独立检验 |
| 复制目录里相同指标是多次复现 | 它们可能是同一结果副本；D2-None精确重放D1-B也不是独立随机证据 |

### 16.3 尚未完成，不能写成已有结论

- `{MSE, PL} × {LossNorm开, 关}` 在统一实现/评估下的3seed析因；其中MSE两格有单seed与受控复跑，PL不归一化有3seed，**PL+LossNorm尚未形成该完整对照**。
- 放大固定λ是否足以复现LossNorm收益；只归一化S/只归一化U与同时归一化的拆分。
- 当前PL中的flip/TTA逐体素可靠性加权正式训练；R0/解剖有离线排序证据，不是已完成加权方法。
- BFAStrong强度扰动在当前PL上的受控迁移，以及强扰动/CE/LCC的完整拆分。
- Copy-paste、异构双网络、SDF任务一致性、外部基础模型纠伪标签等，仅曾出现在建议中；没有在本地找到相应正式结果支撑。
- Teacher去噪A0/A1/A2的seed500/1337；不能补写均值/显著性，也不因文档里有命令就说已启动。
- 全部主要方案的独立选模集与最终测试集分离确认；现有LA/Pancreas历史成绩仍受在线选模影响。

这些条目是证据缺口清单，不是本次授权的新训练计划。

## 17. 复现噪声、设计教训与后续阅读约束

### 17.1 已观察到的运行差异

| 设置 | 已记录best Dice | 解释 |
| --- | --- | --- |
| MT_DS / LA / seed42 | 87.75、86.53 | 约1.22 pp；不同执行细节/非确定性不能当方法收益 |
| MT_DS / Pancreas / seed42 | 77.94、78.33 | 受控复跑约.39 pp；p=0的79.19还改变额外一致性，不能算同配置噪声样本 |
| LossNorm / LA / seed42 | 91.12、90.86 | 约.26 pp；D2-None约90.865是D1-B重放，不能再算独立一次 |
| LossNorm / Pancreas / seed42 | 81.54、82.31 | 约.77 pp；同样不重复计D2-None |
| BFAStrong与其路径变体 / LA | 89.49、89.71、88.47 | 同时存在路径/确定性实现等变化，不能把全差值都归纯随机噪声 |

这些是已观察范围，**不是所有未来方法的统一1.2pp有效性阈值**。不同框架、受控程度和评价窗口有不同方差。V0的seed SD≤.2与同seed跨实现差异也不是同一种不确定性。

### 17.2 已经付过成本、应避免重复的误判

- 固定λ不代表固定梯度预算：T1和C1-E3均见辅助比例随训练增大。
- 高BGS、高CBCD、负参数余弦、去除后损失变大，都没有自动给出receiver应该注入的方向。
- 冻结eval下的局部效应，不能外推train-mode BN/Dropout耦合或长期EMA反馈。
- LCC能反转模型排名；不能只报告有利的后处理版本。
- 恢复训练即便参数/优化器/RNG恢复，也未必恢复worker/采样器；仅有风险与已通过病例ID确认的乱序需分开。
- 与弱基线的总增益需要拆出底座效应；D2新增交互不能把LossNorm已有收益算到自己头上。
- 诊断通过、完整训练完成和研究假设通过是三个独立结论。

若后续要作方法有效性判断，已有材料建议至少3seed、配对病例、保留best与固定终点/末段，且启动前写清判据；这只是后续决策原则，不会把本地历史单seed结果追溯变成充分证据。

## 18. 文件入口与本次核验范围

### 18.1 最小阅读顺序

只提供本文给GPT也能理解全部路线。如果允许附带本地文件，建议同时给以下少量来源：

1. [最新Teacher去噪总结](Exp_TeacherDenoise/README.md)、[正式报告](Exp_TeacherDenoise/MT_DS_PL_TD/Results_TeacherDenoise/summary/comparison.md)及[协议](Exp_TeacherDenoise/MT_DS_PL_TD/README.md)。
2. [C1最终日志](Exp_E4Probe/MT_DS_PL_C1/实验日志/2026-11-12.md)。
3. [V1](Exp_BCCP/MT_DS_DICE/summary/V1.md)、[误差解剖](Exp_BCCP/MT_DS_DICE/summary/anatomy.md)、[T0](Exp_BCCP/MT_DS_DICE/summary/T0.md)。
4. [D1-B LossNorm复核](MT_DS_LossNorm_Channel/analysis/channel_interaction/D1_training_dynamics/DETAILED_REVIEW.md)与[D2最终分析](MT_DS_LossNorm_Channel/analysis/channel_interaction/D2_E3_LU_interaction/D2_RESULT_ANALYSIS.md)。
5. 较早的[11-06复盘](SSL_research_review_2026-11-06.md)、[11-12复盘](SSL_research_review_2026-11-12.md)仅供历史背景；过时状态和建议以本文更新为准。

### 18.2 附件内容

| 附件 | 用途 |
| --- | --- |
| [metric_runs.csv](实验汇总附件_2026-11-13/metric_runs.csv) | 逐路径提取best/test/final与验证窗口；保留复制目录、smoke分类，**不是独立正式run计数表** |
| [online_logs.csv](实验汇总附件_2026-11-13/online_logs.csv) | BCSI和旧MT在线日志重算best/终点/末10次；注意BraTS在线是val |
| [legacy_test_logs.csv](实验汇总附件_2026-11-13/legacy_test_logs.csv) | 旧MT最终测试日志，保留checkpoint；队列日志按模型分段，不能只取最后一个模型 |
| [c1_multiseed.csv](实验汇总附件_2026-11-13/c1_multiseed.csv) | V0/E4/E3的seed均值、样本SD和病例配对区间 |
| [teacher_denoise.csv](实验汇总附件_2026-11-13/teacher_denoise.csv) | A0/A1/A2三种评价口径与同轮差值 |
| [teacher_diagnostics.csv](实验汇总附件_2026-11-13/teacher_diagnostics.csv) | 最新六组6000–15000步诊断中位数 |
| [snapshot_checks.json](实验汇总附件_2026-11-13/snapshot_checks.json) | V0六组+C1十二组+Teacher六组，共24个run的日志/选模/病例均值核验 |
| [v1_readonly_comparison.json](实验汇总附件_2026-11-13/v1_readonly_comparison.json) | V1与V0 seed42现有CSV/验证记录比较，不冒充完整权重重放 |
| [source_index.csv](实验汇总附件_2026-11-13/source_index.csv) | 汇总所用输入路径、字节数、SHA256；便于识别后续文件变化 |
| [document_index.csv](实验汇总附件_2026-11-13/document_index.csv) | 扫描的设计/报告文档入口；包含镜像与继承材料，不是独立实验数 |

CSV以UTF-8 BOM保存，便于Excel打开；同名JSON保留未舍入数值。附件中空字段表示缺少该种指标，不能补0；`best_online`、`test`、`last_val`、`fixed_final`互不替代。`kind=result`只说明不在明显smoke/tests路径，**不自动证明完整、独立或协议合格**；详细限制看正文。

### 18.3 本次实际做了哪些核验

扫描了十个项目/参考目录，读取文档与可用轻量结果文件，过滤源码快照、恢复归档、周期性progress报告等重复产物；从正式JSON/JSONL和旧日志重建台账。没有加载模型权重重新推理，也没有把原始图像/大张量逐个重新分析。

对最近24个PL家族run额外核验：训练日志到15000、验证72次、best步与最大验证Dice一致、test与best一致、nms0/nms1各20病例均值与JSON一致；Teacher六组另核验固定终点metrics和正式manifest全为completed/exit0。旧实验的冻结统计主要来自其原有正式报告，本次没有重新执行bootstrap、冻结干预或训练。

最终来源检查发现Teacher的任务状态与协议文档在整理期间发生更新；已重新读取，并把新增Teacher总结纳入来源索引。数值结果输入未发现同期变化，文档版本变化另保留在附件`source_changes_during_review.json`。

尚缺或有问题的记录已在对应章节披露：旧Pancreas基线崩溃、ACDC部分最终测试失败、A1 .1/LA未完整收尾、历史恢复混杂、选模/测试复用、解剖文字定义差异与单seed限制。未用smoke数字填补这些空缺。

## 19. 持续更新的实验轮次记录与维护约定

本节承接历史复盘，按正式实验轮次追加。每轮结束后保留对应项目内的完整报告，并在这里写一份面向全项目的结论摘要；同时更新第 0.2 节和项目 `TASK_STATE.md`。各项目 README 继续记录本项目的协议和操作细节，本文件负责跨项目的总结果与研究结论。

每轮总结至少包括：研究问题和启动前判据；方法、关键超参数、代码版本及运行矩阵；有效完成数和失败/重跑处理；对照组、多 seed 主指标与差值、病例配对区间或其他适当不确定性；训练末段和必要机制诊断；判据是否通过、能支持的结论及限制；对应最终报告、manifest 和结果文件路径。结果分清正式训练、离线分析、smoke 和复现，写明 best、固定终点、末段均值及评价集协议，不能用部分 seed 代替整轮结论。

### 19.1 已完成轮次：MT_DS_PL_C3 最小边界迁移

- 设计：E4 × LA/Pancreas × seed 42/500/1337 × sham/CBCD/Random/Bottom，共 24 个正式训练。完整协议和预设判据见 [C3 README](Exp_E4Probe/MT_DS_PL_C3/README.md)。
- 完成状态：2026-11-19 00:40（Asia/Shanghai），24/24 最终输出齐全，均到15000步、72次验证且有 best/test 指标；C3 队列状态为 `reported`。初期 CBCD / Pancreas / seed42 曾 OOM，后从 checkpoint 续跑；最终指标核验通过。部分旧 manifest 保留了恢复前的退出码，不能把它误读为最终输出失败。

| 数据集 | 模式 | test nms0 Dice（3 seed，均值±样本SD） | HD95（体素） | ASD（体素） | 末5次验证 Dice 均值 |
|---|---|---:|---:|---:|---:|
| LA | sham | 89.53 ± 0.47 | 7.27 ± 0.47 | 1.91 ± 0.12 | 88.68 |
| LA | CBCD | 89.81 ± 0.04 | 7.59 ± 1.22 | 1.88 ± 0.25 | 89.35 |
| LA | Random | 89.16 ± 0.18 | 8.84 ± 1.38 | 2.14 ± 0.31 | 88.49 |
| LA | Bottom | 89.75 ± 0.04 | 7.00 ± 0.31 | 1.86 ± 0.12 | 89.03 |
| Pancreas | sham | 80.62 ± 0.28 | 6.16 ± 0.42 | 1.67 ± 0.15 | 79.84 |
| Pancreas | CBCD | 80.86 ± 0.50 | 6.07 ± 0.48 | 1.63 ± 0.25 | 79.85 |
| Pancreas | Random | 80.93 ± 0.28 | 6.26 ± 0.23 | 1.88 ± 0.16 | 80.38 |
| Pancreas | Bottom | 80.89 ± 0.33 | 6.38 ± 0.25 | 1.59 ± 0.21 | 80.13 |

- 预设主判据未通过。CBCD−sham Dice 为 LA **+0.28 pp**（病例 bootstrap 95% [−0.08,+0.73]）、Pancreas **+0.25 pp**（[−0.17,+0.79]）；两者都没有达到 +0.4 pp，区间也都跨0。CBCD−C1 E4 分别 +0.16 pp（[−0.02,+0.34]）和 +0.39 pp（[−0.04,+0.93]），同样未过门槛。Pancreas CBCD 均值还低于 Random（−0.07 pp）与 Bottom（−0.02 pp）。末5次验证 CBCD−sham 为 LA +0.67 pp、Pancreas +0.005 pp。
- 结论：本轮没有证实 CBCD E4 迁移带来预设的跨数据集收益；不能由此推断所有边界迁移、其他层级或其他权重都无效。`test.list` 同时用于选模和测试，数值属于内部比较而非独立留出评估。
- 完整预设判据报告：[transfer_report.md](Exp_E4Probe/MT_DS_PL_C3/summary/transfer_report.md)；当前 manifest：[continuation manifest](Exp_E4Probe/MT_DS_PL_C3/Results_transfer/launch_logs/continuation_20261117_172306_985770/manifest.json)；运行状态：[queue_status.json](Exp_E4Probe/MT_DS_PL_C3/queue_status.json)。

### 19.2 已完成轮次：Pancreas E4 边界损失权重对照

- 设计：C1 E4 probe，Pancreas 6-label；λ=.015/.060 各 seed 42/500/1337，六组均完成15000步并通过训练配置、日志和指标核验。匹配参照是既有 C1 E4 λ=.030 同seed结果。
- 主指标：best-validation Student 的 test nms0 Dice。判据为相对 λ=.030 三seed均值提升 >.4 pp 且逐病例配对95% t区间不跨0；病例差先在同seed间平均。

| λ | Dice mean ± seed SD | Δ vs .030 (pp) | 配对病例95%区间 (pp) | 预设判据 |
|---:|---:|---:|---:|---|
| 0.030 | 80.47 ± 0.13 | — | — | 参照 |
| 0.015 | 80.88 ± 0.25 | +0.41 | [-0.36, +1.18] | 未通过 |
| 0.060 | 80.89 ± 0.36 | +0.42 | [-0.04, +0.88] | 未通过 |

- 逐seed结果、HD95/ASD、末5次验证、判据计算和运行来源见[权重对照报告](Exp_E4Probe/MT_DS_PL_C1_WeightSweep/summary/weight_sweep_report.md)。
- 限制：C1 用 `test.list` 在线选模并在同一列表报告指标，故存在自适应选模偏倚；此轮只回答 Pancreas/E4 的权重剂量比较，不能外推至 E3 或 LA。


#### 11月23日完成前的进度记录（历史快照）

- 设计：C1 E4 probe，Pancreas 6-label，仅改变边界损失权重；λ=0.015、0.060 各跑 seed 42/500/1337，共 6 个正式训练。已有同 seed λ=0.030 结果作参照。细节与启动前判据见[本轮 README](Exp_E4Probe/MT_DS_PL_C1_WeightSweep/README.md)。
- 状态：C3 于 2026-11-19 00:40 完成后，本轮自动启动。λ=.015 / seed42 已完成15000步，test nms0 Dice 81.074%；这是单个 seed 的阶段性值，不作权重结论。λ=.015 / seed500 在共享 GPU3 上首次前向遇到 CUDA OOM，且未写 checkpoint；部分输出已归档到 `Results_weight_sweep/weight_0p015/seed_500/Pancreas_6l_oom_attempt1_20261119/`，原日志保留，计划从头重跑。
- 当前队列（2026-11-23）：4组正式训练已完成并通过产物核验，λ=.06 / seed500、1337 两组正在 attempt4，运行在 GPU4/3；0待跑、0最终失败。按用户要求仍不设最低显存门槛，最多并行5组、每卡1组。两组此前 attempt1–3 的 OOM 日志与部分输出均已保留；当前 attempt4 进程已启动，监督器在更新队列。剩余两组完成并核验前，本轮仍为进行中，不写入正式比较结论。监督器 PID 见[supervisor PID](Exp_E4Probe/MT_DS_PL_C1_WeightSweep/schedule.pid)；实时队列和 manifest 见 [queue_status.json](Exp_E4Probe/MT_DS_PL_C1_WeightSweep/queue_status.json) 与[运行 manifest](Exp_E4Probe/MT_DS_PL_C1_WeightSweep/launch_logs/20261118_161110_681487/manifest.json)。
- 22:11状态核查：两组最新训练记录分别为14000、13800步，训练主进程仍存活；此前监督器退出导致状态停在18:30，已用用户服务 `c1-weight-sweep-monitor.service` 接管原进程，队列恢复每15秒更新。全部六组完成后仍需核验测试产物并生成报告，才能解除后续C3低权重消融的等待。
- 六组完成并核验前，不比较部分 seed 的表现；最终报告会核对全部配置、步数、病例配对和预设判据。

### 19.3 后续轮次启动记录（历史快照）

#### C3 Pancreas 低边界权重后续消融：11月23日启动快照

用户指定固定 `Pancreas / E4 / λ=.015 / seed=42`，重跑 C3 的 sham、CBCD、Random、Bottom 四个路由，均为15000步。它是单 seed 的探索性后续矩阵，不替代第19.1节已完成 C3 的三 seed、两数据集预设结论。训练直接调用冻结的 C3 `train.py` 并显式传入 `--boundary_weight .015`，输出与原 C3 分离到 `Exp_E4Probe/MT_DS_PL_C3_Weight015/`。11月23日22:15按用户要求立即派发全部四组，取消等待权重扫描与16 GiB显存门槛，最多四卡并行且避开权重扫描占用的GPU3/4；首次分配为GPU0/1/2/5。失败日志和部分产物保留并自动重试，当前进度以 [C3 λ=.015 队列状态](Exp_E4Probe/MT_DS_PL_C3_Weight015/queue_status.json) 为准。这是11月23日的启动记录；最终完成核验见第19.4节。

后续每一个完整正式实验轮次都依次追加；已有内容不覆盖。若需更改结论，保留原始结论，并写明新的证据、重算口径和修订日期。实验尚在运行时只更新进度，不把阶段性数字并入“已证实结果”。

### 19.4 已完成轮次：C3 Pancreas E4 λ=.015 单seed后续消融

- 设计：Pancreas / E4 / λ=.015 / seed42 × sham、cbcd、random、bottom，共4组独立训练；沿用冻结C3代码和原训练协议。最后一组于2026-11-24 07:10完成，11月25日逐项核验全部15000步、72次验证、测试指标、模型文件和17个源码快照SHA256。

| 路由 | best test nms0 Dice (%) | Δ vs sham (pp) | HD95 | ASD | 末5次验证 Dice (%) |
|---|---:|---:|---:|---:|---:|
| sham | 80.818 | +0.000 | 5.666 | 1.753 | 79.049 |
| cbcd | 80.514 | -0.304 | 8.883 | 2.036 | 79.943 |
| random | 80.893 | +0.075 | 6.311 | 1.517 | 79.114 |
| bottom | 80.764 | -0.054 | 6.352 | 1.663 | 79.063 |

- 结论：本轮单seed的CBCD主指标比sham、Random和Bottom分别低0.304、0.379和0.250 pp，没有显示相对对照的优势；末5次验证的较高均值属于次要描述。本轮不能替代原C3三seed、两数据集结论，test.list复用的选模偏倚仍适用。
- 先前OOM尝试均归档；成功尝试为sham2、cbcd4、random3、bottom4。所有4组最终退出码0，当前无待跑、运行中或失败项。
- 完整结果与产物校验：[低权重迁移报告](Exp_E4Probe/MT_DS_PL_C3_Weight015/summary/transfer_weight015_report.md)；[运行队列](Exp_E4Probe/MT_DS_PL_C3_Weight015/queue_status.json)。

## 附录：术语

| 缩写 | 本文含义 |
| --- | --- |
| L / U / GT | 有标签 / 无标签 / 真实标签 |
| MT / EMA | Mean Teacher / 参数指数滑动平均 |
| DS / PL | 多尺度深监督 / 硬伪标签 |
| LossNorm / N(L) | `L / stopgrad(L)`，分母带epsilon保护 |
| BTV / BGS | 边界内外特征差向量 / 边界梯度选择性 |
| CBCD / CBC | 边界损失的梯度×激活绝对贡献 / 有符号通道贡献观测 |
| BDD | 旧MT中receiver侧边界缺失评分 |
| LCC / nms1 | 最大26连通域后处理；此处nms不是目标检测中的框抑制 |
| Probe | 可为训练辅助头，也可为只观测读出；需看具体是否对骨干反传 |
| Oracle | 只用于诊断/评价的真实标签参照，不是实际训练可用信息 |
| LOCO | 留一病例交叉分析，不能消除骨干已见该病例的训练暴露 |
| MC / TTA | 多次随机预测 / 测试时变换与逆变换聚合 |
| best / final / last5 | 在线选出的最佳模型 / 固定15000步模型 / 最后五次验证均值 |
