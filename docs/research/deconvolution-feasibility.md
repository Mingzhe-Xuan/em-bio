# 备选审计：估计混合组织中的组成比例

状态：2026-12-04 CellBench作者RNA混合CSV已完整取得并Slurm审计，尚未运行
模型比较或建立新颖性。其他真实组织基准的输入仍未完整核验。
当前药物方向继续执行；此备选用于应对其无法产生稳健EM优势的情况。

生物问题是：一份混合组织的RNA由哪些细胞群贡献、各占多少？这是连续
比例估计，能帮助解释炎症或肿瘤样本中的组成变化。必须先区分细胞数量
比例与RNA贡献比例，不能把两个不同的目标混为一谈。

## 已核验的任务匹配预训练管线

[DECONVersation作者仓库](https://github.com/nygenome/DECONVersation)支持
Geneformer、Cell2Sentence、CellHermes及scGPT表示，并在embedding空间
进行NNLS分解。README列有FACS或已知混合计数参考的真实bulk基准。
本地仅缓存官方源码和说明，未安装或执行第三方程序。

固定提交`a777bf2dc75b21d7a34b4ce38512ba355959cf53`，源码文件逐一核对
Git blob SHA1后记录全SHA256，缓存于`cache/deconvolution-audit/`。
[核心求解代码](https://github.com/nygenome/DECONVersation/blob/a777bf2dc75b21d7a34b4ce38512ba355959cf53/deconversation/deconvolution.py)
确认存在NNLS及多种其他求解器，不能只选较弱的默认配置制造优势。
仓库的示例与预测结果不等于完整实测输入；教程引用`hoek_counts.csv`、
`hoek_facs.csv`、`hao800_id.h5ad`等本地文件，尚未核对它们的下载入口、
同一受试者配对、单位、样本数量或完整摘要。模型在5090上的实际兼容性
和微调预算也未验收。

## EM为什么可能自然适用

以下是待检验的计数模型，不是对所有测序实验成立的结论。设已核验参考
谱为列归一化的非负矩阵Phi，混合样本计数为x，测序深度为N：

\[
 x\sim\mathrm{Multinomial}(N,\Phi\theta),\qquad
 \theta_k\ge0,\quad\sum_k\theta_k=1.
\]

隐变量是每个基因读数来自哪个参考群体。E步分配期望读数，M步更新比例：

\[
 \widehat z_{gk}=x_g\frac{\theta_k\phi_{gk}}{\sum_j\theta_j\phi_{gj}},
 \qquad \theta_k^{\mathrm{new}}=\frac{\sum_g\widehat z_{gk}}{N}.
\]

已知参考时该目标对theta是凹的，需与同目标直接优化比较；不能预设EM
求解器更快或更准。平台偏差、漏掉的细胞群、参考谱不匹配及有限测序
都会破坏简单模型。theta通常是RNA比例；细胞比例pi还涉及各群体RNA量s：

\[
 \theta_k=\frac{\pi_k s_k}{\sum_j\pi_j s_j}.
\]

没有额外校准，不能从RNA混合比例自动恢复细胞数量比例。这也是解释
真实FACS/混合计数基准前必须解决的问题。

## 从测量问题提出的可否证机制假设

以下是根据输入和求解接口提出的研究推断，尚未证明是新的发现。
物理RNA谱近似线性混合，但非线性表示f一般不满足

\[
 f(\Phi\theta)=\sum_k\theta_k f(\phi_k).
\]

因此，表示很适合区分纯细胞，并不自动保证它适合线性估计混合比例。
应测试混合后编码与编码后混合的差异、该差异在参考张成空间的投影，
以及真实比例误差。单纯发现表示残差大不能推出比例误差大：与参考空间
正交的残差可能不影响系数。还应检查固定排名/离散token是否把不同混合
比例映射到相同输入；这需要核对实际tokenizer，不能泛称所有FM丢失信息。

若有稳定优势，贡献应是测量与表示的相容条件、可诊断的失败范围及有
实测真值的验证。低成本统计模型打败一个默认embedding求解器不够。
必须保留微调版本、原生多求解器、强计数基线、同模型直接优化、平台
匹配/不匹配与细胞大小校准；并调查已有deconvolution和表示可识别性工作。
当前没有支持“杀掉一批FM”或顶会可发表性的实验结论。

## 已完成的真实RNA混合数据完整性检查

[作者仓库](https://github.com/LuyiTian/sc_mixology)固定commit
7d00ffb0bd043467f365a9358d7312f294f13c9f，四个RNA mix CSV的发布Git blob
和派生全SHA256均核验。服务器直连2933超时失败后，获授权SFTP传完整文件，
2934独立重验成功；2935发现R省略行名表头格式，保留失败记录后明确兼容，
新审计3006独立exit0（6.295秒，源码cab89b3）。v14七份小记录SFTP全SHA
采用，累计294份文件记录；真实矩阵一直仅在Slurm解析。

| 平台 | QC后样本 | 基因列 | 人类Ensembl列 | ERCC列 | 纯RNA参考 | 偏斜三成分混合 | 0.33三等份标注 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| CEL-seq2 | 340 | 14804 | 14777 | 27 | 134 | 124 | 82 |
| SORT-seq | 296 | 15571 | 15527 | 44 | 98 | 124 | 74 |

全部样本ID与元数据精确对应，计数有限非负整数，无零库；保留原始gene轴。
RNA投入量字段mRNA_amount为3.75/7.5/15/30，作者README及
[GEO GSE117617](https://www.ncbi.nlm.nih.gov/geo/query/acc.cgi?acc=GSE117617)
支持pg单位。这是实测RNA混合样本，不能写成真实组织或细胞数量比例真值。

审计的严格sum-to-one检查将82/74行标为invalid_or_missing；原始设计
[RNAmix_design.csv](https://github.com/LuyiTian/sc_mixology/blob/7d00ffb0bd043467f365a9358d7312f294f13c9f/misc/mixture_design/RNAmix_design.csv)
及两份平台设计表已按Git blob核验，表明这批均为有限的0.33/0.33/0.33，
合计0.99，并非已发现缺失比例。mix1和mix2有相同标注，不能把编号数当
独立组成数。共有三种纯参考、三种0.68/0.16/0.16的排列和三等份标注，
七种不同组成。后续应保存原值，显式区分“名义等份=1/3”的假设与
按标注精度构造的真值范围，不能静默归一化后声称精确测量。

仍须解决两道实质门槛：每单位投入RNA的可测转录本产率可能依来源变化，
因此列归一化计数EM直接估计的是可测读数贡献，不自动等于配制RNA质量
比例；ERCC存在也不足以证明它与内源RNA共有一个捕获因子。可用训练内
已知混合物估计来源产率，并给FM相同校准信息，但方案须在模型分数前固定。
另外，井是技术样本，两平台共享原始细胞系/提取RNA，不能把636井当独立
生物重复或独立实验室验证。尚未获得组成估计准确率或非劣证据。

## 第二预训练管线的实际接口审查

补核作者DECONVersation embeddings.py：默认Geneformer V2输入4096，
使用特殊token及第18隐藏层，并在非特殊、非padding的基因token上求均值。
官方Geneformer固定版本1f7fbae4e469a5f4f1af8c111a529cfe1b3829f5的
316M模型恰有18层/1152隐藏宽；104M仅12层，不能直接套第18层默认值。
已固定[316M资源清单](../../configs/geneformer-v2-316m-assets.json)，包含
权重、config及三个原生词典，共1271351570字节；尚未验证5090运行。

[官方模型卡](https://huggingface.co/ctheodoris/Geneformer)明确普通V2排除
肿瘤/永生细胞系训练，并另有癌症continual-learning变体。不能仅比较普通
V2在肺癌细胞系上的结果后泛称FM失败；后续须保留领域适配版本、原生
多求解器和训练内微调，并加入另一模型家族。原State环境正在运行，不作
就地依赖降级；独立环境/实际必要子集编码成本仍需验收。
