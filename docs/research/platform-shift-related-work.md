# 平台偏移方向的额外相关工作核查

核查日期：2026-12-05（本地）。本轮80训练/160目标折在看到新文献和跨平台成绩前已固定并提交；以下发现约束贡献表述，不改变已提交协议。

| 已有工作 | 已覆盖的问题 | 对本项目的限制 |
|---|---|---|
| [Singh等，Genome Biology，2026-08-13](https://link.springer.com/article/10.1186/s13059-026-04222-8)；[代码](https://github.com/AGImkeller/crossplatform_deconvolution) | 已系统研究捕获原理、基因面板、测序深度、细胞数及跨平台反卷积；包含真实肿瘤区域与模拟数据 | “平台影响反卷积”和“做跨平台benchmark”均不是新问题；不能把当前CellBench实验包装成首个此类研究 |
| [Zhao、Vestal、Moore，Briefings in Bioinformatics，2026](https://doi.org/10.1093/bib/bbag184)；[作者代码](https://github.com/anijudy/reference-mixture-matching-deconvolution) | 比较健康/狼疮/混合参考，独立受试者伪bulk以及真实PBMC流式评估 | “参考与目标生物状态不匹配”也已有系统比较；作者仓库明确不含处理后矩阵，不能当作现成processed benchmark |
| [DeMixSC，作者仓库](https://github.com/wwylab/DeMixSC)；[论文](https://genome.cshlp.org/content/early/2024/11/22/gr.278822.123.full.pdf) | 少量配对bulk与单细胞基准识别、缩放平台差异基因，结合加权非负回归 | 不能将“用少量已知混合库估计逐基因平台增益，再接EM”直接声称为新方法 |
| [BEDwARS，Genome Biology，2023](https://link.springer.com/article/10.1186/s13059-023-03007-7) | 在概率模型中同时调整不确定参考与推断组成，参考提供先验 | “把参考也当潜变量并联合EM估计”这一抽象表述不足以构成创新；还需超越已知参考适配方法 |
| [DECONVersation，作者代码](https://github.com/Eastmanmd/DECONVersation)；[2026预印本](https://www.biorxiv.org/content/10.64898/2026.10.02.756356v1.full) | 基础模型表示反卷积、参考细胞类型标签微调，以及真实与伪bulk比较 | 冻结读出失败不足以代表作者最佳方法失败；癌症预训练、任务适配、实际临床目标仍需补足 |

Singh等的真实GeoMx/mIF部分包含已处理的B/T细胞计数及RNA输入，未来可以审计其数值产物而不进行图像算法研究。但相邻组织切片之间并非每个区域都能精确对应，不能把跨平台预测一致性当成独立真值准确率。原文在部分方法中排除不能预测的单核细胞，因此引用其结果也必须保留比较的目标与分母。

Zhao等作者仓库提供新的外部数据线索：GSE174188为狼疮/健康PBMC单细胞来源，GSE107011为真实PBMC bulk/流式来源。它与当前Finotello的GSE107572不同。仓库不含processed数据，尚未逐资源验证轴、流式分母、供体及原RNA单位，不能标记为已经可直接运行，也不能照搬作者分数。另一个processed数据包的[固定源码审计](quasar-source-audit.md)确认了资源线索与局限：GEO公开Monaco处理文件为TPM，包有12个bulk及合并类别，参考还排除树突细胞；不能凭下载方便而跳过目标认证。

当前可信的问题仍是：在相同参考与标签预算下，利用测量模型的统计推断何时能替代经过恰当适配的预训练模型，何时失效。现有两组技术混合实验与新压力测试是证据的组成部分；尚不足以支持新算法或顶会完成结论。任何改进必须明确超越EMixed、DeMixSC、参考适配与现代基础模型强对照。
