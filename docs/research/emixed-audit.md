# EMixed：实验、数据与直接对照审计

EMixed是本题的直接相关工作和必加基线。当前普通RNA计数模型的E/M更新与其RNA分支相同，按来源产率把RNA贡献换成细胞比例的思想也已有。现有EM优于State的案例，不能据此写成我们提出了新的EM反卷积方法。[期刊论文](https://jds-online.org/journal/JDS/article/1416/file/pdf)

## 原实验如何评价

| 原实验 | 比较对象和终点 | 对我们的用途 |
| --- | --- | --- |
| 脑组织分选DNA甲基化 | NeuN+ / NeuN−；scMD、EpiSCORE、HiBED；广义细胞类别汇总 | 可加DNA-only验证；State/Geneformer不能直接接收甲基化，不能用该实验判它们输 |
| EVA-PR血液、220人配对RNA/DNAm | 先比较两个模态估计的一致性；另以实测比例评价RNA-only、DNAm-only、融合结果 | 需区分跨模态CCC与对真值的CCC，前者不是准确率 |
| 同队列融合及下游分析 | CIBERSORT、EPIC、DCQ；融合图还含EnsDeconv；评估细胞比例及atopy关联 | 保留原方法和原指标，但增加RMSE/MAE，不能以相关系数替代比例误差 |

这些内容来自论文§3及图3–7。单模态分别拟合后等权平均是论文采用的融合方式；不能把“联合优化的EM”当成已复现的作者最终管线。原文没有报告State/Geneformer比较。[原文](https://jds-online.org/journal/JDS/article/1416/file/pdf)

## 已固定并实际检查的代码

官方`manqicai/EMixed`固定到`739456c597ca6a2902e295ed7e7ad4283d1ce03a`，原ZIP544256B，SHA `da4a31c4187b98b6840547cb6971f919cc131dc33309eafdd4e6d877d61416ef`。[源码版本](https://github.com/manqicai/EMixed/tree/739456c597ca6a2902e295ed7e7ad4283d1ce03a)

`R/EMixed.R`先按参考列和归一化RNA签名，分别以omega=0、1调用核心，再平均。`R/EM_wrap.R`对甲基化参考和bulk联合quantile normalization。`R/EM_algo.R`的`cell_size`在形参中出现，但函数体未使用。原生R4.5.2微型测试已确认：单独改变cell_size，RNA输出逐值不变；单独改变neutral DNA兼容输入，omega=0输出也逐值不变。[原生核心](https://github.com/manqicai/EMixed/blob/739456c597ca6a2902e295ed7e7ad4283d1ce03a/R/EM_algo.R)

这只是固定公开版本与论文描述之间的实现差异，不证明作者论文所有实验都遗漏了校正，也不能作为我们的算法创新。比较必须同时保留：

1. 固定公开R核心输出，明确是RNA/read贡献。
2. 按论文外加cell-size校正的强版本。
3. 获得与我们相同训练校准信息的版本；在同签名、同产率、充分收敛时，预期应与现有计数模型一致。

新增[Python调用模块](../../src/emfm/models/author_emixed.py)、[base-R caller](../../scripts/emixed_rna_core.R)及[完整8/6fold控制器](../../scripts/run_author_emixed.py)，验证完整源码摘要后执行未经修改的作者函数。纯RNA情景的neutral DNA只是兼容其必填接口，不是测量数据；该入口不冒称完整包、QN或原论文复现。5项检查6.410秒全部通过，包括真实R微型独立MLE等价/论文校正/源腐坏、完整六fold控制器及只18次去重raw拟合、改变outer labels不改变该fold预测、CellBench八fold角色。**两数据3212/3213完整六/八折均已运行并全SHA取回**：同训练校准原生EMixed宏RMSE独立0.01997966、CellBench0.07663666；充分收敛同似然分别0.01912578/0.07616972，重现已有基线，均优于已测State。服务器独立R4.1.2的ldd/矩阵运算/作者tiny已实际通过，见[完整比较](emixed-comparison.md)。[benchmark扩展清单](../../configs/benchmark-emixed-extension-v1.json)明确列出已实施/尚未运行部分。

## 哪些数据现在能加入

| 数据 | 已核实的可得性 | 当前决定 |
| --- | --- | --- |
| EVA-PR 220人原主实验 | 期刊补充ZIP的README明确说明图4–7数据因保密不提供；脚本保留`load("EVAPR.RData")`占位符。仓库四个rda是artificial示例 | 原主实验当前不能公开重跑，不用toy冒充，也不擅自联系作者 |
| Guintivano / Gasparoni | FlowSorted.DLPFC.450k及GSE66351为可追溯公开来源 | 可作DNA分支外部验证，仍需固定版本、供体拆分和参考来源 |
| 已有CellBench / GSE220605 | 原数据、外层折、参考及校准预算已完整采用 | 优先加入三种EMixed RNA控制；不改变原测试集 |
| HADACA3体外配对混合 | 已取得完整公开参考、两个RNA/DNAm混合划分和两份比例文件，发布MD5及本地SHA全部一致 | 作为新的双组学候选；先解决单位、轴和固定划分审计，未跑比较 |
| SRP429744临床血液 | 138人RNA测序及流式比例元数据公开；文献提供的是原始FASTQ路径 | 待确认可取得处理后表达矩阵及资源预算，不能当已准备好的小矩阵 |

来源：[EMixed artificial vignette](https://github.com/manqicai/EMixed/blob/739456c597ca6a2902e295ed7e7ad4283d1ce03a/vignettes/EMixed.Rmd)、[EVA-PR数据共享说明](https://link.springer.com/article/10.1186/s13148-024-01776-x)、[脑组织数据包](https://bioconductor.org/packages/release/data/experiment/html/FlowSorted.DLPFC.450k.html)、[scMD原实验来源](https://www.nature.com/articles/s42003-023-05690-5)、[HADACA3公开资源](https://zenodo.org/records/19677979)、[临床血液数据说明](https://link.springer.com/article/10.1186/s12863-024-01223-z)。

期刊[原始补充ZIP](https://jds-online.org/journal/JDS/article/1416/file/13651)已实际取得，16828B，SHA `80c36fcdc6793ba1ce08bf954a2c8859918a0a9aa7d4d9f2e6f14eced8fef1a4`。其中有Fig3.RData和绘图脚本；RData仅检查对象/维度，主要为预测表与MAE标量，不是原始组学矩阵，不把表格行数当供体数。图4–7脚本依赖未提供的EVAPR对象和部分外部helper，故不能声称已经复现原完整实验。补充材料的直接说明比根据同队列其他论文推断更明确。

HADACA3已下载资源约41.5MB，只作资源完整性及HDF5元数据检查，本地未拟合真实数据。[固定资产清单](../../configs/hadaca3-invitro-source-v1.json)保留发布MD5、本地SHA及每文件字节数。参考RNA为5×15908，DNAm为5×23724；两个体外划分各15库，各有15×5真值。Croissant对RNA参考标注“units ~ CPM/TPM”，故不能直接当raw UMI或真实read深度；需追溯原转换并匹配所有方法输入。训练/测试原划分必须保留。体内HADACA3的真值仅覆盖部分癌细胞类别且来自组织学模型，不能替代完整实测比例。已有GSE220608子系列是bulk/scRNA，不提供配对DNAm，不将其虚构为双组学。

## 对改进方向的约束

HADACA3的2026-11-12 v2已比较常见早/晚融合、误差加权平均和细胞类别选择策略；“改平均权重”不足以成为新贡献。[最新版本](https://arxiv.org/html/2606.05980v2) MOADE也已建模共同细胞组成、模态特异产率和可更新参考；“学一个RNA/DNA产率”同样不能直接声称原创。[MOADE](https://link.springer.com/article/10.1186/s13059-025-03805-1) 平台缩放下的可识别性与不确定性还须对照[MEAD](https://arxiv.org/abs/2202.06420)。

值得继续检验的具体问题是：**只在少数训练样本有配对甲基化时，能否学到可迁移的RNA测量校准，让大量只有RNA的样本准确估计细胞数比例，并明确何时这种迁移会失败？** 这来自多模态检测成本和不完整测量，目标不是把EM与AI硬接。

拟检验的模型写成`q_RNA = normalize(a ⊙ theta)`，DNA提供关于共同细胞比例theta的带噪信息；RNA读数来源和未知theta是隐变量，a是待估共享产率。测试样本无DNAm时不允许使用该信息。仅这套模型形式尚不新颖；需要证明或反驳低配对预算下的可识别条件、参考偏移后的失效诊断以及误差/资源收益，才能决定有无方法贡献。DNAm在肿瘤中也可能受拷贝数和参考偏差影响，不能默认为无误差的细胞真值。

对照至少包括原EMixed、按论文校正的EMixed、同预算校准EMixed、DNAm-only、简单平均、训练内选择的融合、相关MOADE/MEAD及任务匹配FM。若我们的训练使用额外DNAm，FM和其他方法也必须获得同等训练信息；不能用双模态统计模型对RNA-only FM制造胜负。增益只来自已知校准信息或实现修正时，应如实归因，不包装成新算法。当前尚无该新问题的真实结果或顶会级创新结论。

## 后续核实：RNA单位与原生对照

公开生成代码固定到`85789a549e71284307a47f698edac36ffaa0b748`，8个文本资源按Git blob SHA和独立SHA256验证。[来源清单](../../configs/hadaca3-preprocessing-provenance-v1.json)记录：参考脚本对原计数作edgeR归一化CPM，再按细胞类别逐基因取median；体外混合脚本明确读入DESeq-normalized RNA。原始九种细胞中的免疫子类合并后得到五类，再以seed20240分为15/15；HDF5写入函数只保存传入矩阵和轴。不能把这些发布值当原始测序深度或用原始count似然给出精确不确定性。尚未从上游私有中间文件逐值重建Zenodo，保留此来源验证边界。[参考生成脚本](https://github.com/bioinfo-LIG/hadaca3_framework/blob/85789a549e71284307a47f698edac36ffaa0b748/00_paper_reproducibility/1_data_simulations/data_creation/01.1_ref_pdac.Rmd)、[体外混合脚本](https://github.com/bioinfo-LIG/hadaca3_framework/blob/85789a549e71284307a47f698edac36ffaa0b748/00_paper_reproducibility/1_data_simulations/data_creation/01.2_dataset/01.2_dataset_invitro.Rmd)。

真实矩阵轴/数值审计3214因Zenodo direct首范围TCP超时失败，尚无轴完整性结论。新增显式计算作业内SOCKS健康验证获取路径；不能假设登录节点回环可用，下载或审计失败不构成方法负结果。既有本地完整资源副本仍可经SFTP校验传输。

真实人类血液验证已有处理后矩阵路径：omnideconv/deconvData的8份资源12.69MB已完整MD5/SHA取得，Slurm3231/3232完成原轴、显式114标签和159唯一供体审计；仅156供体有FACS，父子门控、缺失来源和参考疾病背景尚未得到完整benchmark认证，见[临床血液来源审计](clinical-blood-audit.md)。此外[ReDeconv](https://www.nature.com/articles/s41467-025-56623-1)已处理细胞转录本量、基因长度及参考表达变异，也使用六来源18混合数据；这些都不能作为我们的原创方法或新数据。
