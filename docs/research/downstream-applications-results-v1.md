# GPGA 的两个真实生物学下游应用

已在两个独立真实队列中取得正向应用结果：胰岛中恢复与血糖代谢相关的
β 细胞 RNA 贡献变化；血液中利用 GPGA 表示预测独立流式免疫表型，并恢复
与年龄相关的变化方向。两例都有三种基因面板和三种样本规模，并与普通计数
混合、非负回归及作者版 EMixed-RNA 比较。

目前证据支持**实际应用价值**。血液任务的点估计优于所完成的有效对照，
但重新训练校准模型的严格 bootstrap 尚未证明相对 EMixed-RNA 的统计优势。
胰岛任务也不能据更小的关联 p 值声称组成估计更准确。以下保留全部预设设置，
包括阴性结果和计算失败，不把应用成功与方法优越性合并判断。

## 1. 胰岛：恢复与 HbA1c 相关的 β 细胞 RNA 贡献

真实问题是：使用独立健康参考解释临床胰岛 bulk RNA 时，能否保留与异常
血糖代谢相关的细胞来源信息？细胞组成和细胞内表达变化都会改变 bulk；
因此这是 GPGA 表达适配框架的实际应用，而不只是重新构造伪混合测比例误差。
[原始胰岛研究](https://doi.org/10.1073/pnas.1402665111)和
[MuSiC 数据与应用](https://xuranw.github.io/MuSiC/articles/MuSiC.html)提供已知
生物学背景。该分析复现已有关系，不宣称发现新的糖尿病机制。

使用 GSE50244 的 89 份 bulk，以及独立 E-MTAB-5061 的六位健康供体、
1,097 个参考细胞。只有 77 份 bulk 有 HbA1c；其余 12 份不填补为正常值。
六个主要类型的主参考及 14 个原标签的复杂度检验，在任何结局拟合之前固定。
GPGA 不使用 HbA1c、年龄、BMI、性别选择基因或程序。主分析预设为 1,000
基因和全部 77 名合格受试者。贡献比例针对所选基因面板的 RNA，不自动外推为
全转录组 RNA 比例或细胞数量比例。

| 方法 | β RNA–HbA1c Spearman ρ | p | 调整后 ρ | 调整后 p |
|---|---:|---:|---:|---:|
| GPGA | −0.4636 | 2.17×10⁻⁵ | −0.4043 | 3.54×10⁻⁴ |
| 多参考计数混合 | −0.4692 | 1.68×10⁻⁵ | −0.4089 | 2.98×10⁻⁴ |
| 合并参考计数混合 | −0.4474 | 4.50×10⁻⁵ | −0.3857 | 6.89×10⁻⁴ |
| 多参考 NNLS | −0.2584 | 0.0233 | −0.1870 | 0.1107 |
| EMixed-RNA | −0.4474 | 4.50×10⁻⁵ | −0.3857 | 6.89×10⁻⁴ |

调整变量为年龄、BMI、性别；使用秩残差的偏相关，残差自由度为 72。
GPGA 主关联的供体 bootstrap 95% 区间为 **[−0.6322, −0.2689]**。
所有模型使用同一参考和基因面板；EMixed 为已有校验作者源码的 RNA 核心，
不将其称为完整多组学流程。此数据上 EMixed-RNA 与合并计数模型的相同
秩关联是实测结果，不是人为复制对照。

GPGA 在不同规模下的 Spearman ρ 如下；九项原始和调整后关联均为负且
p<0.05。嵌套子集由不读取表型的供体哈希顺序确定，不是九个独立复现实验。

| 参考选择的基因数 | 26 人 | 52 人 | 77 人 |
|---|---:|---:|---:|
| 500 | −0.4935 | −0.3964 | −0.4562 |
| 1,000 | −0.5425 | −0.4214 | −0.4636 |
| 2,000 | −0.4428 | −0.3601 | −0.4085 |

供体配对重采样进一步比较同一 77 人上的关联差异。GPGA 减 EMixed-RNA 的
ρ 差为 −0.0162，95% 区间 **[−0.0605, 0.0226]**，不能确认差异。相对 NNLS
的差为 −0.2052，区间 **[−0.3500, −0.0545]**，支持更强的负向生物关联；
这仍不是细胞比例精度的检验。多参考计数模型的主关联略强于 GPGA。

**适用边界：**把原参考全部 14 个标签纳入后，1,000 基因 GPGA 的主 Spearman
关联降为 −0.1160（p=0.315；调整后 p=0.480）。不能改用该设置下显著的
未调整 Pearson 检验来替换主终点。额外标签含单个细胞、共表达和未分类群，
结果提示当前方案对参考标签复杂度有限制，原因尚不能仅凭此实验归结为
某一种机制。原始完整参考运行 4062 的优化器异常也保留；4065 通过应用层
失败记录完成所有设置，500 基因下仍有两份 GPGA 拟合未通过，未删样本报分。

该病例支持恢复**与代谢表型相关的 RNA 来源贡献**，没有组织学细胞数量
真值，不能据此声称发现 β 细胞数量减少、证明因果或获得细胞数估计精度。

## 2. 血液：从 bulk RNA 恢复流式免疫表型及衰老趋势

真实问题是：已有 bulk RNA 时，能否用参考约束的低维解卷积表示恢复
可测的免疫表型，并保留年龄相关的免疫变化？原 Morandini 队列有同批供体
的 RNA 与独立流式测量；原研究报告 NK 增加、总 T 和 CD8 T 减少。
[原始测量与衰老研究](https://doi.org/10.1007/s11357-023-00986-0)。这三个方向
在观察 GPGA 结果前已固定。

使用全部 156 名 RNA–流式配对受试者，年龄 20–74 岁。GPGA 从独立分选参考
推断六维 RNA 来源贡献；之后用固定 ridge 校准预测八个原始流式读出。
校准按原受试者分成六折：主分析每折用 130 人训练、26 人测试，每人只有
一次留出预测。年龄从未用于组成拟合或流式校准，测试者流式不参与其预测。
所有方法使用相同参考、面板、折及监督预算。

这是**需要训练流式标签的下游免疫表型预测**。八个门控字段有重叠，不强制
和为一，也不把 RNA 贡献称为绝对细胞比例。缺少流式训练标签的无监督
解卷积不能直接继承这里的数值结果。

主分析恢复了三个预设年龄趋势，并与独立流式表型有正相关：

| 预设读出 | 原流式与年龄的 r | GPGA 留出预测与年龄的 r | 三终点 BH q | 留出预测与实际流式的 r |
|---|---:|---:|---:|---:|
| NK | 0.3067 | 0.2400 | 0.00383 | 0.4594 |
| 总 T | −0.2223 | −0.3184 | 0.000153 | 0.5669 |
| CD8 T | −0.2418 | −0.2270 | 0.00437 | 0.2399 |

三个基因面板、全体 156 人的校准预测都恢复三个方向，三终点 q 均小于 0.05。
未校准的 GPGA RNA 贡献仅总 T 的年龄关联有统计支持；NK 和 CD8 T 没有。
因此不把校准预测结果解释为无监督推断已直接恢复全部年龄关联。

八个原始流式读出的主分析宏 RMSE：

| 方法 | RMSE |
|---|---:|
| GPGA 表示＋留出校准 | **0.053477** |
| 合并参考计数表示＋相同校准 | 0.054412 |
| 多参考 NNLS＋相同校准 | 0.058028 |
| EMixed-RNA＋相同校准 | 0.054283 |
| 各训练折均值 | 0.065933 |

多参考计数模型未通过全部原始样本的收敛门禁，未用删样本后的分数参加此表。
GPGA 相对 EMixed-RNA 的 RMSE 点估计下降约 1.48%。不同规模完整结果如下：

| 基因数 | 52 人：GPGA / EMixed | 104 人：GPGA / EMixed | 156 人：GPGA / EMixed |
|---|---:|---:|---:|
| 500 | 0.071943 / 0.060333 | 0.053544 / 0.054380 | 0.054779 / 0.055713 |
| 1,000 | 0.056267 / 0.056157 | 0.052351 / 0.053135 | 0.053477 / 0.054283 |
| 2,000 | 0.054958 / 0.054696 | 0.052316 / 0.052720 | 0.053659 / 0.053767 |

GPGA 在 104/156 人的六种设置均有更低误差，52 人的三种设置均未超过 EMixed；
500 基因、52 人还差于训练均值。这说明监督预算和面板规模影响应用稳定性，
不能概括为所有规模都有优势。

### 重新训练后的不确定性

对固定留出预测作配对 bootstrap 得到的区间较窄。进一步以原受试者为单位
进行 2,000 次 bootstrap，保留每个受试者所有副本的原折，且在每次重采样中
重新计算标准化并训练每个校准模型，以纳入监督训练变化。外部参考和其
无监督 GPGA 表示固定；折重叠不被当作额外独立样本。

主分析配对 MSE 差定义为 GPGA 减对照：

| 对照 | MSE 差 | 重新训练 bootstrap 的 95% 区间 |
|---|---:|---:|
| 合并计数 | −0.0001009 | [−0.0004247, 0.0000897] |
| NNLS | −0.0005075 | [−0.0008896, 0.0000766] |
| EMixed-RNA | −0.0000869 | [−0.0003565, 0.0001233] |
| 训练均值 | −0.0014873 | **[−0.0020903, −0.0005111]** |

因此，独立免疫表型可恢复、相对均值有可验证收益；目前相对其他解卷积
方法的优势属于数值结果，未获该更严格区间的支持。年龄关联检验及其区间
基于原固定留出预测，应与重新训练后的误差区间区别解释。

## 3. 证据、复现与可写入论文的定位

两例的共同价值是将解卷积结果连接到独立生物测量：第一例是无需目标表型
监督的代谢关联，第二例是有明确流式训练预算的免疫表型预测。可以写为
应用有效性章节，不能写成两个新发现机制或两项全面战胜现有方法的证明。
若需要强化顶会级临床结论，仍需新队列的外部重复及更完整的适用方法比较。

| 阶段 | 实际 Slurm 作业 | 产生源码 |
|---|---|---|
| 来源/轴/表型审计 | 4059 | `9d22331b2228c6e5c22bea179b0b555c0fc4d42d` |
| 血液与六类胰岛拟合 | 4060 / 4061 | `70134e8719e0f5bb5a84575bbec436b374a9407b` |
| 完整标签失败保留后的拟合 | 4065；原失败 4062 保留 | `f5a427d16bec508ceab79a2faa18b5775415f79c` |
| 三个应用的终点分析 | 4063 / 4064 / 4066 | `f5a427d16bec508ceab79a2faa18b5775415f79c` |
| 重新训练与配对关联 bootstrap | 4067 | `bec23299148296c717edd5a80501d865f15afdca` |

小型完成记录和统计输出经完整 size/SHA-256 SFTP 核验，保留在本地忽略目录
`results/native-task-records/20261211_downstream/`。数据、预测、程序和优化器
诊断保存在独立的服务器运行目录，未加入普通 Git。原四个比例基准、GPGA
数学模型和已发表源码快照没有覆盖或重跑。

参见 [前瞻方案与数据来源](downstream-applications-v1.md)、
[复现入口](../../scripts/downstream_applications/README.md)及
[实现与统计接口](../../src/emfm/evaluation/downstream_applications/README.md)。
配图同时保留 Nature/ICML 两种风格及 PDF/SVG；图中的阴性复杂度检验和
跨零区间不得删除后改称普遍鲁棒。

最终图由 Slurm 4069、源码 `e34c03ab7d6442c52aa25176522b2ca5f2608366`
产生，四个 PDF 页面已完成边界、字体、文本及逐页视觉检查。初版的 ICML
指数缺字已改为数学字体并重新生成；原图归档保留。交付文件：

- Nature：[胰岛](../../output/pdf/gpga-downstream/nature/islet-application.pdf)、[血液](../../output/pdf/gpga-downstream/nature/blood-application.pdf)。
- ICML：[胰岛](../../output/pdf/gpga-downstream/icml/islet-application.pdf)、[血液](../../output/pdf/gpga-downstream/icml/blood-application.pdf)。
- [可编辑绘图源码](../../scripts/downstream_applications/figures.py)；每个 PDF 旁保留同名 SVG，可直接编辑文字及矢量对象。

胰岛图依次展示：主方案五方法的关联及供体区间、三面板×三人数的 GPGA
关联、六类与 14 标签参考的比较。血液图展示：测得及留出预测的年龄关联、
GPGA 减 EMixed-RNA 的 RMSE 差、每次重新训练后的配对 MSE 区间。血液误差
热图色阶截断在 ±0.002，单元格数字保留实际差值；正值表示 GPGA 误差更大。

### Suggested application-section text

We evaluated GPGA in two real bulk cohorts with independent biological
measurements. In human pancreatic islets, an external healthy reference
supported inference of beta-cell RNA contributions associated with glycemic
status. Across 77 donors with measured HbA1c, the prespecified 1,000-gene,
six-type analysis yielded a Spearman correlation of −0.464 (95% donor-bootstrap
interval, −0.632 to −0.269), which remained negative after adjustment for age,
BMI and sex. The association was retained across three reference-selected gene
panels and three nested cohort sizes. Its difference from EMixed-RNA was not
resolved by paired bootstrap. Incorporating all 14 reference labels weakened
the association, identifying a limitation of the evaluated reference setting.

In 156 independently assayed blood donors, GPGA-derived RNA contributions were
used in a fixed, subject-held-out calibration to predict eight original flow
cytometry readouts. The predicted immunophenotypes recovered the prespecified
age-related increase in NK cells and decreases in total and CD8 T cells, with
concordance against the measured readouts. The primary macro RMSE was 0.05348,
compared with 0.05428 for the matched EMixed-RNA readout. Subject bootstraps
that refitted the calibration supported improvement over the training-mean
control but did not resolve the difference from EMixed-RNA. These applications
connect reference adaptation to metabolic associations and measurable immune
phenotypes while distinguishing RNA contribution from cell counts and
supervised phenotype prediction from unsupervised composition inference.


## BLEND 强近邻扩展

现已完成[两种原生 BLEND 的同输入比较](downstream-blend-results-v1.md)。
血液默认 BLEND 的主 RMSE 为 0.054377，GPGA 为 0.053477；严格监督读出
重拟合区间仍跨零。胰岛两种 BLEND 的主 HbA1c ρ 均约 −0.4657，与 GPGA
的 −0.4636 接近，不能宣称 GPGA 优势。完整三面板、三样本规模、14 标签
阴性敏感性及 EMMAP 结果见扩展报告。本报告原预测、端点及图均保持；
新增计算不作为独立生物学重复，不改变组成真值主表的既有结论。
