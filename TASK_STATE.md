# E4Probe 延续实验状态

更新：2026-11-25 10:42（Asia/Shanghai）。历史快照保留；当前状态以文末最新检查和实时队列为准。

## 用户目标

在本目录的 E3 / E4 边界监督基础上，延续 `../MT+DuCiSC+BGCE/MT-DuCiSC` 第一版的通道评分与边界特征迁移思路。用户已授权继续实现和实验，不需要再次确认常规代码修改与验证。

## 持续实验总结要求

- 用户要求：每当一整轮预先定义的正式实验完成，都要将完整结果总结进仓库根目录的[唯一总汇 README](../README_全部实验总结.md)，后续轮次继续追加在该文件中，作为全项目实验总结。
- 完成一轮是指该轮正式矩阵全部结束、结果文件核验并生成最终报告；完成后追加独立轮次小节，不覆盖历史结论，并同步更新总汇顶部摘要和本状态文件。
- 若轮次尚未完成，只记录当前进度并注明“进行中”；不把部分 seed、smoke 或离线分析写成完整训练收益。

## 已确认事实

- `MT_DS_PL_C1`：四尺度 MT_DS_PL + 单层 E3 或 E4 边界 probe，12 次训练全部完成，原始源码、权重、日志与 Excel 保持原样。
- E4 相对 V0 的 Dice：LA +0.2749、Pancreas −0.1616 个百分点；E3：−0.3004、+0.0488。未通过原有辅助边界监督的收益判据。
- 当前 C1 不包含 CBCD、BDD、供体匹配或特征迁移。辅助损失结果不能直接替代完整迁移假设的检验。
- 第一版包含上述机制，但其单输出、无伪标签 warmup 的训练流程与当前框架不同。移植时保留当前四尺度监督和前 2000 步 warmup。
- 沙箱内 `torch.cuda.is_available() == False`，`/dev` 下无 NVIDIA 设备；随后通过沙箱外执行确认 SSL29 可使用 7 张 A100。用户已指定 SSL29 并授权按空闲 GPU 运行，不需要再询问环境或启动许可。

## C2：先验证通道排序

- 目录：`C2_CBCD/`，协议在 `C2_CBCD/README.md`，在正式分析启动前写好。
- 12 个现有配套 final Student / probe checkpoint，仅分析有标签训练病例；eval、冻结参数，仅 detached 特征求梯度。
- 每病例 2 个固定完整尺寸 patch，CBCD Top / Bottom 16 通道遮挡，对照 8 次随机遮挡；保留所有跳过记录；按病例汇总和 bootstrap。
- `tests/verify_analysis.py` 已在 SSL29 / CPU 通过：原编码器特征一致、公式和遮挡独立核对、BN / 模式 / 参数梯度 / RNG 无干扰、本地 crop 确定性。
- 正式离线分析运行命令：

```bash
.conda/envs/SSL29/bin/python -u Exp_E4Probe/C2_CBCD/scripts/analyze.py \
  --device cpu --cpu_threads 4 --output_dir Exp_E4Probe/C2_CBCD/Results_offline
```

- **已完成**：12/12 checkpoint，168/168 有效 patch，16128 条通道评分，耗时 86.1 秒。E4 和 E3 在两个数据集均通过前置敏感性判据。`C2_CBCD/Results_offline/report.md` / `summary.json` 为完整结果；SHA256 记录输入 checkpoint、配置、训练数据和相关源码。这里只证明 probe 的通道敏感性，不证明迁移或分割收益。

| 层级 | 数据集 | Top−Random 边界损失增幅 | 病例 bootstrap 95% |
|---|---|---:|---|
| E4 | LA | 1.32078 | [1.11412, 1.49657] |
| E4 | Pancreas | 0.87606 | [0.68214, 1.07542] |
| E3 | LA | 5.26326 | [4.96471, 5.54045] |
| E3 | Pancreas | 8.26754 | [7.82550, 8.77740] |

## C3：最小迁移实现与正式训练

- 目录 `MT_DS_PL_C3/`，源自 C1 的源码副本，旧实验未修改；`BASE_SOURCE.json` 保留 C1 源码校验值。
- 已实现四尺度网络 encode / decode 接口、全局边界统计迁移、独立随机供体 generator 与 checkpoint 状态、每次训练源码快照与 SHA256。
- 实验首轮 E4 × LA / Pancreas × seed 42 / 500 / 1337 × sham / cbcd / random / bottom = **24 次，从头训练**，每次 15000 步。`none` / 零强度保留 C1 原路径，sham 与启用迁移组有相同前向 / Dropout 顺序但不注入残差。
- 超参数与预设收益判据：见 `MT_DS_PL_C3/README.md`。BDD 与匹配留待单独消融。
- CPU 验收全部通过，记录 `MT_DS_PL_C3/tests/acceptance.txt`：初始化、四尺度前向和梯度、C1 none / 零强度轨迹逐位一致、旧版迁移数值、梯度方向隔离、随机路由状态恢复、LA / Pancreas CLI 训练与 checkpoint 重载、反转隐藏无标签 GT 不影响任何训练状态。
- 完整尺寸 GPU smoke：LA 和 Pancreas 各 6 步，提前到第 3 步启用迁移，仅作实现检查；显存峰值 5729.49 / 5082.31 MiB，迁移残差非零、损失和梯度有限。输出在 `MT_DS_PL_C3/tests/outputs/gpu_smoke_*_cbcd`，不得计作正式结果。
- 正式队列于 **2026-11-13 17:09:37** 启动（Asia/Shanghai），SSL29，调度器 PID **1348557**；至少 8000 MiB 空闲显存，单卡最多一个本阶段进程，自动排队；训练失败停止启动后续 run。
- 调度控制：`MT_DS_PL_C3/queue_control.json`；日志：`MT_DS_PL_C3/queue_20261113_170937.log`。
- 正式 manifest：`MT_DS_PL_C3/Results_transfer/launch_logs/20261113_170940_047368/manifest.json`。它是运行状态的主要依据，记录 24 次任务的 pending/running/finished/failed、GPU、PID 与退出码。
- 首组 sham / LA / seed42 已在 GPU5 开始训练。后续分配以实时 manifest 为准。
- `finalize_c3.py` 监控队列，完成后自动运行固定判据的 `scripts/report_transfer.py`；监控状态在 `MT_DS_PL_C3/queue_status.json`，最终报告为 `MT_DS_PL_C3/summary/transfer_report.md` / `.json`。训练未完成时该报告只列待完成项。
- **源码已冻结**：调度器会检查哈希，修改 C3 `code/`、`scripts/`、README 或基础清单会停止后续排队任务。新增独立分析文件和更新本状态文档不影响队列。

## 最近一次运行快照

2026-11-13 17:13:09（Asia/Shanghai）：5 个 run 已启动，19 个排队，0 个失败。

| 模式 | 数据集 | seed | GPU | PID |
|---|---|---:|---:|---:|
| sham | LA | 42 | 5 | 1349013 |
| cbcd | LA | 42 | 2 | 1353913 |
| random | LA | 42 | 3 | 1359197 |
| bottom | LA | 42 | 0 | 1364179 |
| sham | Pancreas | 42 | 4 | 1370601 |

调度器会按 GPU 显存情况继续排队；此静态快照不替代实时 manifest。完成监控 PID 1369999，控制文件 `MT_DS_PL_C3/finalizer_control.json`。

## 2026-11-16 续跑状态

- 首轮调度器已因 `cbcd / Pancreas / seed42` 在第 420 步遇到共享 GPU 显存 OOM 而停止派发。核对训练 CSV、测试指标和日志后，实际确认 5/24 完整、1/24 中断、18/24 未启动；原 manifest 中 4 个 `running` 状态是过期记录。
- 失败任务的最新 checkpoint 在第 1 步。续跑前已把超过 checkpoint 的部分 CSV 备份到该输出目录的 `pre_resume_*` 子目录，再从 checkpoint 恢复，避免重复统计未保存状态的训练步。
- 续跑脚本：`continue_c3_remaining.py`（位于 `Exp_E4Probe/`，不改动 C3 冻结源码）。父进程 PID **2233114**；最多并行 2 组、要求启动时至少 9000 MiB 空闲显存，遇到 OOM 最多从 checkpoint 重试；完成后自动运行固定判据报告。
- 新 manifest：`MT_DS_PL_C3/Results_transfer/launch_logs/continuation_20261116_153822_536396/manifest.json`；实时状态：`MT_DS_PL_C3/queue_status.json`。
- 最近核实：5 组完成、2 组运行、17 组排队、0 组失败。`cbcd / Pancreas / seed42` 从第 1 步恢复，运行于 GPU3；`random / Pancreas / seed42` 首次运行于 GPU5。

## 2026-11-17 当前检查

- 上述续跑父进程后来退出，旧 manifest 在 12 组完成时停止更新；两项标为 `running` 的 Pancreas / seed500 任务实际已完成 15000 步并写出测试指标。结合每个输出目录的训练 CSV、`best_metrics.json`、`test_metrics.json` 与训练日志，确认已有 **14/24** 组完成。
- 截至 2026-11-17 20:28，最新 continuation manifest 显示 **14 完成、1 运行、9 排队、0 失败**。运行中为 `random / seed500 / Pancreas_6l`，GPU4，PID 3452797。其余待运行包括 seed500 的 Pancreas bottom，以及 seed1337 的 8 组。
- 14 组阶段性 Dice：LA（seed42、500 两 seed 均值）sham 0.89408、cbcd 0.89788、random 0.89101、bottom 0.89762；Pancreas sham 0.80631、cbcd 0.80646（均为 seed42、500），random 0.80691、bottom 0.80776（目前只有 seed42）。这些尚非最终三 seed 判定；Pancreas 上 CBCD 暂未超过 Random / Bottom 的 seed42 结果。
- 已重启脱离会话调度器，父进程 PID **3127573**。它从磁盘指标确认并跳过 14 组已完成任务，仅排剩余 10 组。新 manifest：`MT_DS_PL_C3/Results_transfer/launch_logs/continuation_20261117_172306_985770/manifest.json`；启动日志：`MT_DS_PL_C3/continue_c3_20261117.log`。
- 当前队列状态以最新 manifest 为准；调度器继续按空闲显存阈值排队，完成矩阵后会自动生成固定判据报告。总汇 README 的正式 C3 结果小节须等完整矩阵和报告核验后追加。

## 2026-11-18 当前检查与新权重对照轮次

- C3 最新 continuation manifest（2026-11-18 16:13）：21/24 完成、2 运行、1 排队、0 失败。运行中为 `cbcd / Pancreas / seed1337`（GPU2）与 `random / Pancreas / seed1337`（GPU0）；待运行 `bottom / Pancreas / seed1337`。进程核对确认 continuation 父进程 PID 3127573 仍在运行；以 `MT_DS_PL_C3/queue_status.json` 与 manifest 为实时状态依据。
- 新增 `MT_DS_PL_C1_WeightSweep/`：Pancreas、E4 probe、边界损失权重 λ=.015/.060，各 seed 42/500/1337，共6组；沿用 C1 原训练代码与配置，仅改权重。C1 E4 λ=.03 同 seed 结果作参照。
- 启动前判据：best-validation Student 的 test nms0 Dice 为主指标；alternate weight 相对 .03 的三 seed 均值须高出 >0.4 pp，且先对同 seed 的逐病例差求均值后，病例配对95% t区间不跨0。末5次验证和 HD95/ASD 为次要描述。此规则继承 C1 的既有门槛；test.list 同时用于在线选模和报告，须保留该偏倚限制。
- `schedule_weight_sweep.py` 已独立登记六组，并在 C3 launcher/training 进程退出后才启动；要求至少9000 MiB空闲显存、每卡最多一组、最多并行两组。脱离会话调度器 PID 1449356 当前等待 C3。尚无该轮训练结果。实时状态：`MT_DS_PL_C1_WeightSweep/queue_status.json`；计划与操作细节见该目录 README。
- 所有六组完成并核对配置、15000步、best/test 指标后，调度器会生成本轮报告并更新 `README_全部实验总结.md` 与本文件；不把未完成矩阵写成结果。

## 2026-11-19 最新运行状态

- **C3 已完成并报告**：24/24 最终结果齐全，全部15000步、72次验证，`queue_status.json` 为 `reported`。CBCD E4 的预设跨数据集收益判据未通过：CBCD−sham Dice 为 LA +0.28 pp（病例 bootstrap 95% [−0.08,+0.73]）、Pancreas +0.25 pp（[−0.17,+0.79]），均低于 +0.4 pp 且区间跨0；Pancreas CBCD 还略低于 Random/Bottom。完整表格和结论已写入总 README 第19.1节；报告在 `MT_DS_PL_C3/summary/transfer_report.md`。test.list 复用的选模偏倚仍适用。
- **Pancreas E4 权重对照仍在进行**：λ=.015/seed42 已跑完；test nms0 Dice 0.81074 仅为单 seed 阶段结果。λ=.015/seed500 首次训练在 GPU3 前向时 CUDA OOM，未留下 checkpoint；失败目录已保存在 `_oom_attempt1_20261119/`，原日志不变。没有把该次尝试计作完整 run。
- 2026-11-23 更新：恢复监督器后核验到此前3个运行进程都已完成15,000步并写出测试产物，4/6组现已完成验证。剩余 λ=.06 / seed500、1337 已在 GPU4、GPU3 启动 attempt4；两组此前三次共享卡 OOM 的日志和部分输出均保留。显存门槛仍为≥1 MiB，最多并行5组、每卡一组。队列当前4完成、2运行、0待跑/失败；矩阵未完成前不写正式比较结论。实时状态以 `MT_DS_PL_C1_WeightSweep/queue_status.json` 和对应 manifest 为准。
- C1 E3/E4正式矩阵已完成，C2是已完成的离线分析，Teacher去噪六组已有正式报告；目前权重对照正在运行，另有下节C3低权重四组消融等待其完成。运行状态以各自 `queue_status.json` 为准。

## 2026-11-23：C3 低边界权重 Pancreas 后续消融（进行中）

- 用户指定在 `Pancreas / E4 / boundary_weight=0.015 / seed=42` 下重跑 C3 的四个迁移路由：`sham`、`cbcd`、`random`、`bottom`，共 4 个 15000-step 训练。它是单 seed 的后续消融，独立于已完成的 C3 24-run 三 seed 主矩阵，不能替代其预设统计结论。
- 训练仍直接使用冻结的 `MT_DS_PL_C3/code/train.py`，显式传入 `--boundary_weight 0.015`；没有修改 C3 源码或覆盖原始结果。启动清单含 C3 的 17 个源码 SHA256，输出位于 `MT_DS_PL_C3_Weight015/Results_transfer_weight_0p015/`。
- 调度器作为 SSL29 用户服务 `c3-weight015-pancreas-transfer.service` 运行。22:15按用户“全部恢复和启动”要求，取消等待权重扫描及16000 MiB门槛；显存为正即可派发，最多四卡并行，避开正在运行其他E4Probe训练的卡。四个路由均已派发到 GPU0/1/2/5；现有权重扫描两组继续在GPU3/4运行。失败尝试保留日志并归档部分输出，每路由最多五次；OOM后的同一GPU需较失败启动时多出256 MiB才再次尝试。实时状态见 `MT_DS_PL_C3_Weight015/queue_status.json` 与 `launch_logs/`；本轮仍为进行中。

## 2026-11-23 22:11 全局状态核查

- V0 PL基线6组、C1 E3/E4共12组、Teacher去噪6组的训练CSV均到15000步，测试文件和训练结束标记齐全；原C3的24组也逐项核对了这些完成产物。C2离线分析为12/12完成，不能算新增训练结果。
- 权重扫描：4/6完成；λ=.060/seed500（GPU4，PID1215298）与seed1337（GPU3，PID1215304）分别到约14000、13800步，两组均在attempt4。额外同命令PID经父子关系核实为DataLoader worker，没有重复启动正式训练。
- 原权重扫描监督器已退出，状态停在18:30；已恢复为用户服务 `c1-weight-sweep-monitor.service`（Restart=on-failure），接管原两组进程，队列恢复每15秒刷新，后续仍执行完整产物核验与报告生成。
- C3低权重后续四组均未启动，服务正常，阶段为 `waiting_for_weight_sweep`；权重扫描报告完成后才检查该轮既有显存条件。当前无新增训练失败；早期OOM尝试仍保留。


## Pancreas E4 边界权重对照完成（2026-11-23T23:12:59+08:00）

- λ=0.015、0.060 × seed 42/500/1337 六组均完成15000步；全部训练配置与最终指标通过自动核验。
- 正式报告：`Exp_E4Probe/MT_DS_PL_C1_WeightSweep/summary/weight_sweep_report.md`；逐seed输出位于 `MT_DS_PL_C1_WeightSweep/Results_weight_sweep/`。
- 与 C1 E4 λ=0.030 同seed对照；本轮仅覆盖 Pancreas、E4。


## 2026-11-25 完成核验与当前状态

- 当前已登记队列无未完成训练：原C3为24/24，权重扫描6/6，C3 λ=.015后续消融4/4，均已完成；当前运行0、待跑0、最终失败0。宿主机未发现本项目训练进程，两个用户监督服务已正常结束。
- 权重扫描最后一组于11月23日23:12完成；正式报告和总汇19.2节已存在。λ=.015与.060相对.030的三seed均值分别提高0.41与0.42 pp，但病例配对区间均跨0，预设判据未通过。
- C3低权重四组最后于11月24日07:10完成；11月25日核验配置、15000步、72次验证、20病例测试、模型文件及各自17个源码快照哈希。报告：`MT_DS_PL_C3_Weight015/summary/transfer_weight015_report.md` / `.json`；总汇19.4节已追加。
- 单seed Dice：sham80.818%、CBCD80.514%、Random80.893%、Bottom80.764%；CBCD主指标未超过三个对照。保留此前OOM日志与归档，未将其计作独立完整训练；不能由单seed结果推断稳定方法收益。
- 上文“进行中”和旧PID均为带日期的历史快照，以本次完成核验及队列终态为当前状态。
