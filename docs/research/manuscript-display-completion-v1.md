# 图表结果补齐与采用记录

2026-12-13 完成。此次补齐图表所需的实验与数据，并生成可编辑图稿。

当前展示采用分组消融、匹配效率和参考删除的柱状或分组柱状图。误差柱从零起画；随机组柱高为五个种子的中位数，同时显示全部种子和最小—最大范围；效率保留对数时间轴及原测量标准差。容量和状态趋势、富集矩阵及真值—预测散点保留原图形类型。来源留出损失面板已删除，分组与容量消融图为两行三个数据集的 a-b 面板。

最新只读重绘为 4575，源码 `dac288238f4740979372fa515337f8379ac1f60f`；沿用 4574 父包的原始数据，没有重评分或拟合。下列链接指向删除来源留出损失展示后的版本；[原图版](../../output/pdf/cspa-completion/review-gallery.pdf)与[上一柱状图版](../../output/pdf/cspa-completion-bars/review-gallery.pdf)保留用于追溯。

[图表预览](../../output/pdf/cspa-completion-no-nll/review-gallery.pdf)、[完整索引与图注口径](../../output/pdf/cspa-completion-no-nll/README.md)、[主结果表](../../output/pdf/cspa-completion-no-nll/main-results.md)已经生成。误差均使用绝对 RMSE × 100，状态积分和漂移使用原始 MSE 与 L1 单位。GSE220605、Baron、Kang 为主文基准，CellBench 集中放入附录。

## 补齐内容

| 内容 | 已完成结果 |
| --- | --- |
| DSSC 匹配效率 | 复用已完成并核验的 4557；同次 12 CPU/48 GiB 独占分配，三次冷启动、五次条件整批重拟合，保留全部四任务 |
| 完整 14 类型胰岛 | 采用已完成的 PCC 主分析：89 人拟合、77 人 HbA1c，三个基因面板；同时保留核心类型、血液 156 人及读出重拟合区间 |
| DSSC 参考删除 | 新增 12 个删除身份、124 个查询—条件重新拟合任务，三次初始化共 372 份完整有限预测；固定查询与同步删减队列两种设计均完成 |
| 主结果及逐类型诊断 | 11 个方法、44 项方法—数据集原评分重放；231 项类型误差，10,692 个查询—类型真值与预测点 |
| 分组与容量消融 | 分组对照、五个随机种子、M=1/2/4/8/16 容量及失败分母齐备 |
| 实测状态挑战 | 原方法与 DSSC 的绝对误差、L1 漂移、供体曲线及原始积分齐备 |
| 功能组织 | 使用当前 GO BP/Reactome/KEGG 联合校正家族；完整 86,900 项检验、来源分配、覆盖及复现表均已取回 |
| 附录表格 | 数据集/协议、基线预算、完整效率、CellBench 比较、类型编号映射及完整分析数据均已整理 |

参考删除保持原查询、真值、基因面板、作者核心与 RNA 读出，删除实际来源供体后重新构建来源谱、32 个来源派生辅助输入、marker 与参数选择。原生 CV 使用未标注查询表达和来源派生输入，评分对象为参考恢复；查询比例和临床标签均不参与选择。固定查询设计复用被删除供体原本已排除自身来源的精确旧预测。全部初始化与拟合状态保留。

[参考删除预设方案](dssc-reference-deletion-plan-v1.md)和[完整 DSSC 主比较报告](dssc-major-baseline-results-v1.md)分别记录设计与其他已采用实验。主表 DSSC 使用三次初始化的均值和标准差；逐类型及散点诊断明确使用初始化 0。

## 图与表的使用

主图包括程序学习/消融、实测状态、功能组织、匹配效率，真实应用复用原 GPGA 图并另附新增 DSSC 比较数据。每张图均有 PDF 与可编辑 SVG。参考删除、类型热图、四套散点图与 CellBench 学习/容量结果归入附录。

- [数据集与协议附表](../../output/pdf/cspa-completion-no-nll/appendix-dataset-protocol.md)列出类型数、评测单位、参考/查询划分与目标单位。
- [临床主终点表](../../output/pdf/cspa-completion-no-nll/data/application-primary-endpoints.tsv)同时保留 core/full 胰岛与血液结果；原始完整 JSON 和区间见结果包。
- [完整绝对误差数据](../../output/pdf/cspa-completion-no-nll/data/main-results.tsv)、[类型误差](../../output/pdf/cspa-completion-no-nll/data/per-type-errors.tsv)、[散点数据](../../output/pdf/cspa-completion-no-nll/data/prediction-scatter.tsv)可直接用于重排版。
- [参考删除绝对误差](../../output/pdf/cspa-completion-no-nll/data/reference-absolute-errors.tsv)与[三次初始化明细](../../output/pdf/cspa-completion-no-nll/data/DSSC-reference-initializations.tsv)均已提供。

当前图稿保留不利结果：DSSC 在实测状态挑战中的积分误差与漂移低于 GPGA；CellBench 的学习结果及效率方向也完整保留。完整 14 类型胰岛中，两方法的相关性方向与核心类型范围不同，区间和完整终点均保留。另一个额外的原 RMSE 选参敏感性在完整 14 类型范围仍只有 500 基因面板完成，PCC 主分析三个面板均已完成。

## 核验与来源

新增参考删除生产者 4558–4569、汇总 4570 均退出 0，源码 `4141b5baf882b57dbce4b724dabe5491ac87800f`；只读数据导出与作图 4573 退出 0，源码 `abafdc45b98141947791f2dd711cacdf195e4eba`。65 份原生产者文件均完成大小、完整 SHA-256、成功回执及 SFTP 临时文件核验。复用的旧结果保持原生产者与校正家族。

参考删除七项测试、绝对误差/样本身份/旧结果格式六项测试均通过；原 DSSC 十一项回归测试通过。十一张图逐张经过 Poppler 渲染及视觉检查。首次两次纯导出因旧样本命名及表字段差异停止，诊断原样保留；修复仅处理身份映射和字段读取，44 项原评分重新核对通过，没有重新训练对照或降低验收标准。

原生产者清单见结果包 `completed.json`、`adoption.json`；追加文字表、复用 CellBench 图及合并预览单列在 `documentation-manifest.json`。图表链接已补到 `docs/paper/intro.md` 对应位置。现有英文论文与 `manuscript-nature.pdf` 保持原文件，机制与流程示意图可按新结构继续排版。
