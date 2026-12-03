# Panobinostat条件先验：加强比较基线

本项是发布模型的条件适配与公平性对照，不作为新算法贡献。
固定[来源及单位配置](../../configs/panobinostat-published-prior.json)。

原作者固定药物表将S1030记为Panobinostat (LBH589)。[厂家证书](https://www.selleckchem.com/coa/LBH-589-COA-S103011.html)
将同一catalog对应到该药物及CAS 404950-80-7；[厂家结构信息](https://www.selleckchem.com/products/panobinostat-lbh589-hdac-inhibitor/cas-number.html)
和[Tahoe药物表](https://huggingface.co/datasets/tahoebio/Tahoe-100M/viewer/drug_metadata/train?p=1)
报告相同的结构字符串。该对应仅用于转移已发布的药物条件先验，
不表示两实验的制剂、时间、细胞背景或响应相同。

发布ST映射已通过全资产SHA与weights-only检查。精确标签为DMSO_TF
控制及Panobinostat 0.05/0.5/5.0 uM，换算为0/50/500/5000 nM。
目标SciPlex3的物理nM单位已由原始来源核实。泛化reader拒绝未核验任务、
不同catalog、不同时间或编码单位；不对其他药物猜测别名。

## 固定的基线变体

| 变体 | 条件特征 | 初始化保留的信息 |
| --- | --- | --- |
| zero | 3维训练限定log1p剂量多项式 | 原条件encoder权重，零投影 |
| published-drug-mean | 上述3维及正剂量指示 | 控制与三个已发布药物向量的均值 |
| published-panobinostat-dose | 上述3维及4个浓度basis | 各发布节点的原生one-hot输入 |

剂量basis在log1p(nM)坐标上分段线性，权重非负且和为1；其输入端点
之外clip，不宣称原生模型在这些剂量外进行了可靠外推。训练区间中的
10和10000nM仍可通过数值残差适配。条件投影及原模型权重随后可训练，
因此精确节点性质仅在初始化时成立。spec随安全checkpoint恢复，不能
仅恢复权重后再用旧3/4维特征作预测。

保持原先数据、种子、学习率/步数网格、decoder预热、集合大小及主终点。
先做真实原生一折smoke，再独立报告各变体的完整HPO、固定训练trace校准
和校准感知HPO。不会根据外层分数删掉较强变体或切换主要终点。
不同维数的adapter会消耗不同的初始化随机数；当前比较是完整管线的基线
比较，不能仅凭单种子差异将变化因果归因于条件信息。

原发布配置写明batch_col=sample、cell_type_key=cell_name；细胞系标签
库存不等于1344个batch embedding的索引。新研究batch仍显式使用发布
batch均值初始化，未经核验不替换为某个cell-type码。输出头仍为各层训练
限定1000基因，原始2000输出基因次序及预训练重叠仍属未解决限制。

本轮[固定强化基线计划](../../configs/sciplex3-prior-robustness-v1.json)先在
已见过外层分数的A549/100nM开发折执行mean与dose节点两条完整管线，
各保留固定训练限定校准，另做dose节点的校准感知HPO；旧zero及其强校准
全部保留。它是保守的基线核验，不能把同一开发折当作新的确认性证据。
