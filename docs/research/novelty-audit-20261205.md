# 相关工作补查：约束研究问题，暂不新增实验主线

本次只读文献核查服务于当前RNA反卷积课题。新数据线索尚未下载、审计或训练，不计作完成的benchmark。当前已采用的[EMixed比较](emixed-comparison.md)、[原版NNLS控制](geneformer-author-nnls-comparison.md)与负结果继续保留。

## 已有工作已经覆盖的想法

| 工作与核查来源 | 对当前贡献表述的限制 |
|---|---|
| [MEAD，arXiv v5，2025-09-28](https://arxiv.org/abs/2202.06420v5) | 已研究跨平台逐基因缩放下的可识别性及估计不确定性。不能把一般的“参考偏移可识别”“给比例加置信区间”当新问题。 |
| [iDCF，PLOS Computational Biology，2026-08-27](https://journals.plos.org/ploscompbiol/article?id=10.1371/journal.pcbi.1014727)；[源码](https://github.com/gstaryu/iDCF) | 已用通路/PPI先验和伪混合监督，并比较多个真实流式队列。普通原始表达MLP不是专用深度反卷积SOTA；“生物知识＋网络”本身也不足以构成创新。 |
| [cfRNA benchmark，Genome Biology，2026-12-02](https://link.springer.com/article/10.1186/s13059-026-04362-x) | 已比较八类方法、多器官参考和稀疏/降解条件，并纳入监督DECODE。转向血浆cfRNA或再做参考敏感性，不自动解决新颖性。临床关联也不能替代组成真值。 |
| [Syto，arXiv v5](https://arxiv.org/abs/2607.04987v5)；[完整附录](https://arxiv.org/html/2607.04987v5) | 其页面注明NeurIPS2026；比较含MethylBERT、EM类CelFiE及分类概率到MLE的读出。不能把“给基础模型输出接EM”作为未经探索的新点。 |

## 甲基化方向的具体边界

Syto附录B.7已比较一般多类MLE与MethylBERT式MLE，讨论概率校准和类别先验敏感性；B.10还强化了CelFiE参考冻结控制。其MLE失败不是我们的实验，也不能通过换成同目标EM就宣称解决。D.3对覆盖缺失采用先验收缩，说明观测机制值得核查，仍不是一个已证明的新方法缺口。[论文附录](https://arxiv.org/html/2607.04987v5)

作者提供[冻结v1.0.0源码](https://github.com/CompEpigen/syto/releases/tag/v1.0.0)、[数据仓库](https://doi.org/10.48804/JM4BOS)及[Hugging Face镜像](https://huggingface.co/datasets/CompEpigen/syto.1.0)，声明包含处理后数据、模型与伪混合。尚未逐文件核验大小、供体划分、原始观测与预测缓存、完整摘要及实际可运行范围，不能标记前置条件已齐备。它是可审计的相邻问题线索，当前不启动新下载或改变RNA主线。

## DECONVersation临床数据与适配范围补查

[作者当前仓库](https://github.com/nygenome/DECONVersation)列出的真实队列包括Hoek、Finotello、Morandini、Cobos、脑和视网膜；Morandini按五类报告，另有两套伪混合。因而本项目156人队列是独立供体的外部验证场景，**不是前人未使用的新数据集**。当前八项原始仪器读出与五类比例是不同目标，不能混用成绩；具体五类门控转换仍须核对源码，不能据仓库标签认证分母。

[2026-10-02预印本的方法段](https://www.biorxiv.org/content/10.64898/2026.10.02.756356v1.full)明确采用18层V2 Geneformer末层cell表示、4096token；参考细胞类别微调，并在类别不平衡时下采样。还采用Cell2Sentence410M/2B（每句200基因），并提供2B的LoRA适配。因此现有V1/104M冻结读出、伪混合头及原NNLS函数控制不能代替完整作者微调/316M/C2S管线，也不支持已经推翻论文结果。该工作为预印本；本次访问全文URL受限，以上方法信息来自作者仓库及可检索的原文方法段，没有完成全图表复核。

## 当前值得保留的研究问题

我们自己的证据表明已有EMixed也能优于已测State，因此新问题应围绕**实验信息何时足以使经典测量模型替代经过恰当适配的基础模型，以及这种结论何时失效**。混合标签预算、参考深度与独立供体、源RNA产量、平台及原始测量目标应分别控制。普通EM、标准校准、参考条件数或重复已有平台benchmark均不是新算法贡献。

临床外部验证仍需保留原流式门控语义；若另做原始流式读出预测，应明确这是预测实验读出，与恢复真实叶细胞比例是不同科学目标，并在任何成绩出现前另冻协议。不得为补齐外部验证而静默归一化、补零，或将父类与子类拼成一个simplex。新问题是否足以形成顶会工作，仍须以实测机制、强对照和清楚超越前人的证据判断。
