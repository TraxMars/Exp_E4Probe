# C3 Pancreas E4 λ=.015 后续消融（已完成）

核验日期：2026-11-25T10:42:33+08:00。正式矩阵：Pancreas / E4 / λ=.015 / seed42 × sham、cbcd、random、bottom，共4组；最后一组于2026-11-24 07:10（Asia/Shanghai）完成。

四组均完成15000步、72次验证，配置、训练步序、测试20病例、源码快照17个SHA256、best模型和末次checkpoint均已核验。主表为best-validation Student的test nms0指标；Dice以百分数、Δ以百分点、距离以体素表示。

| 路由 | Dice (%) | Δ vs sham (pp) | HD95 | ASD | 末5次验证 Dice (%) | 成功尝试 |
|---|---:|---:|---:|---:|---:|---:|
| sham | 80.818 | +0.000 | 5.666 | 1.753 | 79.049 | 2 |
| cbcd | 80.514 | -0.304 | 8.883 | 2.036 | 79.943 | 4 |
| random | 80.893 | +0.075 | 6.311 | 1.517 | 79.114 | 3 |
| bottom | 80.764 | -0.054 | 6.352 | 1.663 | 79.063 | 4 |

CBCD−sham为-0.304 pp，CBCD−Random为-0.379 pp，CBCD−Bottom为-0.250 pp。本轮单seed的best指标未显示CBCD相对三个路由对照的优势；CBCD末5次验证均值较高是次要描述，不替换主指标。

本轮为单seed探索性后续消融，不能替代原C3三seed、两数据集预设结论，也没有证实低权重下的稳定收益。test.list同时用于在线选模和测试，仍存在自适应选模偏倚。

早期OOM尝试的日志和部分输出保留在原目录，成功尝试分别为2/4/3/4；失败尝试未计作完整训练。

完整运行与产物校验值：[transfer_weight015_report.json](transfer_weight015_report.json)。原始清单：[launch manifest](../launch_logs/20261123_163604_684323.json)。正式输出：[Results_transfer_weight_0p015](../Results_transfer_weight_0p015/)。
