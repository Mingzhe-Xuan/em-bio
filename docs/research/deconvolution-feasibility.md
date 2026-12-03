# 备选审计：估计混合组织中的组成比例

状态：2026-12-03来源初审，未取得完整实验输入、未运行比较，未建立新颖性。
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
