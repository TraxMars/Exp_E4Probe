# Exp_E4Probe：Gemini可读取的轻量实验项目

这是完整本地项目的纯文本导出版，保留核心源码、方法说明、实验报告，以及52组正式训练的config/best/test JSON。已移除权重、逐迭代大日志、重复source快照、OOM残留和嵌套压缩包。完整本地项目未改动。

## 建议阅读顺序

1. [统一结果表](research_review/summary/all_configurations.md)：20个配置的Dice/Jaccard/HD95/ASD均值与跨seed样本标准差。
2. [当前任务状态](TASK_STATE.md)与[全项目摘要快照](research_review/README_全部实验总结.md)。
3. C1：[README](MT_DS_PL_C1/README.md)、[CHANGES](MT_DS_PL_C1/CHANGES.md)、[实验日志](MT_DS_PL_C1/实验日志/2026-11-12.md)。
4. C2：[设计](C2_CBCD/README.md)、[离线报告](C2_CBCD/Results_offline/report.md)、[汇总JSON](C2_CBCD/Results_offline/summary.json)。
5. 权重扫描：[说明](MT_DS_PL_C1_WeightSweep/README.md)、[三seed报告](MT_DS_PL_C1_WeightSweep/summary/weight_sweep_report.md)。
6. C3：[设计](MT_DS_PL_C3/README.md)、[三seed正式报告](MT_DS_PL_C3/summary/transfer_report.md)。
7. 低权重后续消融：[说明](MT_DS_PL_C3_Weight015/README.md)、[单seed报告](MT_DS_PL_C3_Weight015/summary/transfer_weight015_report.md)。
8. [Baseline六组证据与其他资料索引](research_review/README.md)、[后续实验使用说明](NEXT_EXPERIMENTS.md)。

## 代码入口

- C1：[VNet](MT_DS_PL_C1/code/networks/vnet_ds.py)、[边界probe](MT_DS_PL_C1/code/boundary_probe.py)、[训练](MT_DS_PL_C1/code/train.py)。
- C2：[通道评分与遮挡](C2_CBCD/code/channel_analysis.py)、[分析入口](C2_CBCD/scripts/analyze.py)。
- C3：[VNet](MT_DS_PL_C3/code/networks/vnet_ds.py)、[边界迁移](MT_DS_PL_C3/code/boundary_transfer.py)、[损失](MT_DS_PL_C3/code/objectives.py)、[训练](MT_DS_PL_C3/code/train.py)。
- [完整文件及SHA256](LIGHT_MANIFEST.json)、[逐seed机器可读结果](research_review/summary/all_runs.json)。

## 已完成范围与解释限制

V0 baseline6组、C1 E3/E4共12组、权重扫描6组、原C3三seed24组、C3低权重单seed4组，共52组训练均15000步、72次验证。C2是12个checkpoint的离线分析，单独记录。当前没有新增待跑矩阵。

总表采用best-validation Student的test nms0。跨seed样本标准差与逐病例标准差不同；单seed不报标准差。test.list同时用于选模和报告的偏倚仍存在。`training_boundary_diagnostics.csv`仅为训练期观测，不是最终测试Boundary F1。本导出不更改既有预设判据或历史结论。

仅分析不需要下载权重或数据。可先运行`python tools/validate_light_repo.py`核对导出，再用`python tools/summarize_light_results.py`从保留的test JSON复算全部20个配置。
