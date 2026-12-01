# 后续实验使用说明

截至2026-12-01，已登记的正式训练均完成，本文件没有新增待跑实验矩阵。先阅读统一结果表、各轮报告和TASK_STATE；原C3三seed结果、权重扫描与单seed低权重后续消融分开解释。

## 读取和核验现有结果

```bash
python tools/validate_light_repo.py
python tools/summarize_light_results.py
```

上面两项仅需Python标准库，不读取训练大日志，不启动GPU任务。完整训练完成性在导出前已经核验；轻量版可以复核保留指标与配置的完整性。

## 安排新的训练

训练代码、requirements和CLI入口均保留。数据集、模型权重没有随仓库上传；在有数据的环境中显式传入`--data_root`，并为新轮次选择独立的`--output_dir`，不得覆盖当前JSON证据。例如先查看CLI：

```bash
python MT_DS_PL_C1/code/train.py --help
python MT_DS_PL_C3/code/train.py --help
python MT_DS_PL_C3/scripts/launch_transfer.py --help
```

正式启动前记录假设、对照、seed矩阵和固定判据，使用新输出目录。训练会在运行环境中生成权重和大日志，根.gitignore阻止它们再次撑大GitHub版本；只提交源码、配置和经过核验的轻量结果。新矩阵未完成时只更新进行中的进度。

## 原恢复与重算脚本的依赖

`MT_DS_PL_C1_WeightSweep/continue_weight_sweep.py`、`MT_DS_PL_C3_Weight015/launch_c3_weight015.py`面向原工作区的完整manifest及输出；不要在新clone上把它们当作已登记任务的恢复入口。原`report_transfer.py`需要逐验证JSONL，C2重新分析还需要C1 checkpoint和数据，这些输入需从原工作区取得。现有最终结果可直接读取summary和每组best/test JSON。

不把训练期边界诊断当成测试集边界指标，也不把单seed低权重结果写成三seed证据。全项目持续总摘要的可读快照位于`research_review/README_全部实验总结.md`；原工作区的根README仍是规范维护位置。
