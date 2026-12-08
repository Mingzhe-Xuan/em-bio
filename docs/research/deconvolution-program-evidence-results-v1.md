# 原程序的生物学描述：真实热图、配对表达与Reactome

原20个生物案例全部通过来源/查询轴、参考、来源RNA暴露、查询幅度与RNA读出重放。Slurm3764生成完整证据；3765仅修复长标签、并列显示普通ORA与表达/检出率匹配对照，并汇总已经计算的结果。原模型、分组、数值表和检验均未重跑或覆盖，两个生产者全部146产物SHA各自通过核验；3765全部68张单页PDF及摘要通过SFTP完整SHA采用。

本页保留原Reactome-only结果；新增[Reactome/KEGG联合功能描述](deconvolution-reactome-kegg-results-v1.md)已完成原20案例、21008项检验和20张新富集图，使用独立的新联合BH家族。四张来源/查询/留出表达表与本页原分析逐字节相同；不复制或覆盖以下原q值。

## 观察与限制

- 每个案例分别展示来源程序相对RNA暴露、查询拟合偏移与功能富集；Kang另外有8位留出供体的配对表达热图。共68张PDF及对应SVG，配对表有192条程序×类型×供体观测，实际配对供体数仍为8。程序编号仅在各折内部有效，Baron没有虚构处理轴。
- Reactome官方人类GMT包含2874个条目。限定在各折原面板、实际来源支持和唯一symbol可注释背景后，共有15244个程序×条目检验。20/20案例有普通ORA的BH q≤0.05命中，只有16/20至少有一个命中同时通过表达量/真实来源单位检出率匹配对照的BH q≤0.05。下表保留全部零结果；多个程序/通路重叠命中不等于独立发现。
- 匹配对照采用1000次固定分层标签置换，保持每层程序大小。两类p各自在每个案例的全部程序×条目×数据库内联合BH；没有声称跨20案例的FDR控制或20位独立病人。Kang两条件和重叠训练参考不能充当新增供体。
- 固定首个control案例（Kang供体101）的图显示翻译、核糖体/rRNA处理相关注释集中于一个程序；它的来源程序在同条件参考中学习，不能称为已识别IFN响应。配对表达图还存在只有5个基因的小程序及较大的相对变化，后续须结合基因、原始计数、稳定性及匹配零假设核查，不直接命名为通路激活。
- 已完成的是原程序的功能注释与独立表达描述；后续[独立响应匹配检验](deconvolution-response-evidence-results-v1.md)已完成原8位供体全部200项比较，13/192项方向一致性达到联合BH阈值、8项较小交互比较无命中，未改原富集或预测。[固定组成机制曲线](deconvolution-fixed-rna-mechanism-results-v1.md)也已完整采用，120点中116完整、4缺失；独立IFN最大强度下计数程序高于严格free。KEGG联合分析、参考分子深度与真实供体保留已另行完成；跨折稳定匹配、技术混合任务图、GO、细胞/查询深度及缺基因曲线仍未完成。富集、热图不证明干扰吸收的因果机制或比例估计准确性。

## 全部案例

| 数据集/留出案例 | 程序×条目检验数 | ORA q≤0.05 | ORA与匹配对照q均≤0.05 |
|---|---:|---:|---:|
| kang / 101 / ctrl | 796 | 68 | 55 |
| kang / 101 / stim | 796 | 63 | 55 |
| kang / 1015 / ctrl | 812 | 65 | 38 |
| kang / 1015 / stim | 812 | 72 | 54 |
| kang / 1016 / ctrl | 800 | 67 | 59 |
| kang / 1016 / stim | 800 | 67 | 59 |
| kang / 1039 / ctrl | 836 | 71 | 42 |
| kang / 1039 / stim | 836 | 65 | 49 |
| kang / 107 / ctrl | 820 | 68 | 57 |
| kang / 107 / stim | 820 | 71 | 65 |
| kang / 1244 / ctrl | 812 | 67 | 53 |
| kang / 1244 / stim | 812 | 45 | 0 |
| kang / 1256 / ctrl | 788 | 66 | 64 |
| kang / 1256 / stim | 788 | 59 | 53 |
| kang / 1488 / ctrl | 788 | 69 | 66 |
| kang / 1488 / stim | 788 | 68 | 60 |
| baron / human1 / unpaired_baseline | 564 | 13 | 0 |
| baron / human2 / unpaired_baseline | 600 | 48 | 0 |
| baron / human3 / unpaired_baseline | 576 | 35 | 32 |
| baron / human4 / unpaired_baseline | 600 | 37 | 0 |

## 证据与复现

- [协议](deconvolution-biology-capacity-robustness-v1.md)、[入口](../../scripts/program_evidence/README.md)、[固定配置](../../configs/deconvolution-program-evidence-v1.json)。源程序/主解卷积默认不变。
- 原分析源 `9d89cfd3e6ad5c6444cd0f8b048c7aac75fc99c9`，3764清单SHA `8c8ee780e0e0dc6348a98e3fab4f1840cefad743a28fbe68c63c7df492993a2a`；独立重绘源 `87b20e86237ddcf2922d7a6d403cf7274f2689e7`，3765清单SHA `6c2abface0f3d54b764f82376453731d0a7c6e665ea4255a8119ebd7f03691fc`。五份输入科学表复制后SHA逐项保持，模型与富集不重算。
- [Reactome官方导出](https://reactome.org/download/current/ReactomePathways.gmt.zip)，2026-12-08取得，GMT内容SHA `a9feaa3ae9bbb746422cba77a669813de627fb15b7d7478b67c8d57020ec26ae`。上游数字发行号尚未独立确认，以完整内容SHA冻结快照，不编造版本。
- 本地采用目录 `results/native-task-records/20261208_program_evidence/3764` 与 `3765`。固定样例为 `case0-enrichment.pdf`、`case0-log2_relative_panel_response.pdf`；全部案例及无命中情况保留，文件名编号按原案例顺序，不按显著程度挑选。完整数值表保留生产者结果目录，不提交普通Git。
