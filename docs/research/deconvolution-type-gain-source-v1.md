# 类型增益：先检验来源是否存在要保留的耦合

这是[上一候选](deconvolution-type-gain-next-v1.md)的来源机制实验，尚无真实
结果，不把来源拟合成功写成query解卷积改善。原四组、所有gene和roles
不变，原count程序分组及其每个A/B训练分组完全冻结，不重新学分组。

## 从实际计数拟合

将原来源gene计数按原分组相加，得X_mkd；k是类型，d是实际共享来源
条件，m是程序。仅实际存在的type/context进入数据和prior，missing不补
成观测。N_kd=sum_m X_mkd。模型

X_:kd | N_kd ~ Multinomial(N_kd, P_:kd)，
P_mkd = softmax_m(c_mk + b_mk t_md)。

每个非背景程序有一个共享context活动t_md，各类型增益b_mk可不同，
亦可反号。c_mk描述基准程序mass。最大的训练RNA程序作背景，其logit
为0；这是一项明确的参照/模型假设，未证明该程序生物上不响应。
换背景可能改变rank-one约束，不能假装这个选择完全无关紧要。

正prior每实际type/context总强度1，按该类型的平滑pooled程序mass居中；
不当额外RNA观测。整数是明确multinomial source likelihood；fractional
只作许可后的working score。所有来源RNA exposure仍由原counts给出。

固定t，对(c,b)的log likelihood凹；固定(c,b)，对t也凹。交替优化并
审计全部初始化、单调目标及规范化后的梯度。活动中心化、增益RMS为1
和符号规范不改变任何概率；SVD只初始化，不替代计数似然。联合拟合
非凸，不称全局最优。这类bilinear logit/association模型并非新统计工具。

## 可用性不是看query分数

需要有可解释的共享condition、每类型至少两个真实context、至少三个
context、连通覆盖图以及超过规范化参数数目的观测约束。另检查source
logit Jacobian相对于每程序两项gauge的局部秩。该检查不等于全局识别、
稳定的有限样本置信区间或query RNA份额识别。

Kang/Baron使用真实donor对齐；query donor整个人在来源之外。CellBench
的mRNA input mass是共同技术条件，不称共同生物刺激。GSE的重复编号
本身不能证明跨类型共享驱动，明确unverified，不伪造配对或独立验证。
这些条件来自来源语义和覆盖，绝不依据query精度打开/关闭模型。

## 冻结来源检验

只使用原count3661/3665/3664完整parent与源分割。A使用其原本合格的
训练分组拟合响应，B仅评分固定概率，再反向；B不重新学增益或活动。
老count训练分组不合格的方向，所有本次比较均保留失败，不补组或
偷偷接受未收敛分组。原panel由全外层训练选定，不声称nested gene
selection；外层来源重叠，不是新独立患者确认。

对同一训练分组比较：pooled、所有类型同增益、类型特异增益、类型
增益置乱后重拟合(c,t)、saturated来源概率。置乱若只是每列整体符号/
尺度变化，模型族不变，明确不是有效负对照。保留全部失败分母、RNA
加权和type等权评分，不因一项有利就推断原RNA份额改善。

原生8/6fold全部构造且保留每个独有source geometry；无实际独立pure
library重复处明确unavailable，不read-thin造重复。重用完整分组与A/B
记录避免让新分组变化和类型增益混杂，也节省重复EM计算。

## 决策与创新边界

若类型耦合不能预测来源、置乱不差、局部增益不可估或数值检查失败，
保留负证据，重新审查/替换这个假设；不硬把更自由模型送进query声称
有意义。来源支持也只是进入bulk检验的前置证据，不保证份额误差下降。

本仓库已有共同gene context、单一共享刺激的type-specific log-linear响应
和coherent来源坐标。本候选只增加几个活动，不能自动形成顶会贡献。
后续需要明确展示保留了哪些来源响应信息、是否减少比例/响应混淆，
并比较同族EM/direct及近邻联合表达模型。当前实现没有新query拟合、
FM比较或论文新颖性结论，所有旧实现/default保留。

实现接口见 [model](../../src/emfm/models/type_gain_programs/README.md)、
[evaluation](../../src/emfm/evaluation/type_gain_programs/README.md) 和
[Slurm entries](../../scripts/type_gain_programs/README.md)。
