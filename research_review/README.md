# 核心科研证据索引

这个轻量仓库直接提供纯文本，免去再次解析ZIP文件。全部资料已在主分支展开。

- [统一结果表](summary/all_configurations.md)：52组正式训练、20个配置。
- [CSV](summary/all_configurations.csv)、[JSON](summary/all_configurations.json)：Dice/Jaccard/HD95/ASD均值与跨seed样本标准差。
- [逐seed指标及原始证据哈希](summary/all_runs.json)：原训练路径仅作provenance；`evidence_path`是本仓库实际可读取路径。
- [训练期边界诊断](summary/training_boundary_diagnostics.csv)：(10000,15000]步有限值中位数及记录数。不是最终测试Boundary F1；`boundary_dice`是损失。
- [Baseline说明与实现](Baseline/MT_DS_DICE/README.md)、[六组Baseline结果](Baseline/MT_DS_DICE/Results_baseline_pl/)。
- [全项目总摘要原文快照](README_全部实验总结.md)：其他历史项目的工作区链接并未全部纳入本研究仓库，请以本页和根README的有效链接读取当前项目资料。
- [完整文件哈希清单](../LIGHT_MANIFEST.json)。

多seed标准差采用样本标准差；单seed标准差为空。test.list复用于选模和报告的限制不变。原始权重、逐步日志、源码快照和OOM归档保留在原完整工作区，精简不改变历史结果。
