# 未知克隆扩增/消失分布的可选计数模型

此独立分支学习后代分布，不再将它作为已知输入。既有双状态、GEM、矩、分档及有限核原型保持。
生物目标是单状态克隆的未来观测数量分布，不输出物理birth/death速率或所有初始克隆数量。

`FamilyModelSettings`明确候选初始数量、物理harvest、各技术设计的capture、早期入组门槛及选择模型。
一个留下细胞的晚期观测后代为：概率1-v无后代，概率v产生正整数几何族，延续参数r。
这是无界有效观测后代模型，不截尾；v包含生物消失与晚期未记录的影响，不能叫真实存活率。
`PreparedFamily(X,Y,design,settings=...)`仅接受已观测早期/晚期数量及技术设计，压缩重复三元组。
入组只由X决定，Y=0保留。候选初始数量范围超出数据支持时拒绝，不按生成真值扩大或剪裁。

潜变量为初始N与产生非零观测后代的祖细胞族数K。给定N,X，潜在未观测细胞数m=N-X，
每个成为非零族的概率a_d=v*(1-h)/(1-h*q_d)。K给定m为binomial，Y给定K为正几何和。
精确对有限N/K求和计算无界Y的概率。各设计的早期入组概率s_nd进入联合计数似然。

`fit_family(prepared,optimizer='em'|'direct',settings=FamilyFitSettings(...))`：

- EM的v更新是一维凹目标的有界求根，r是期望额外后代数占总后代数；
  总体初始数量log权重M步为`sum n_j eta_j-sum n_d logsumexp(eta+log s_d)`，是凹优化。
  权重块预算有限时只要求Q改善，因此实现是带观测似然单调门禁的GEM。
- direct用同一观测似然、同一初值、同一概率/log权重边界与解析梯度，不能把优化器差别当生物模型优势。
- 两者均用投影分数检查收敛，保存全部初值和EM轨迹；无全局最优证书。
  权重log边界是显式候选总体模型约束，不能将落在边界的解解释为精确总体组分。

`predictive_log_probabilities`给`p(Y|X,design)`；给定早期X后，入组事件已确定，选择因子取消。
`predictive_from_parameters`另支持精确零权重的参考分布，供拟合完成后的oracle评分，不参与训练。
negative_binomial.py提供相同X/技术元数据输入的条件NB基线：均值与离散度均可变化，共8参数。
它是传统计数基线，不是foundation model；NB本身也不覆盖所有可能的计数分布。

初始候选支持、选择归一化、已知capture及所有优化预算均显式可选。
`ignore_enrollment_negative_control`故意忽略队列选择，训练目标与正确模型不可直接比数值；
留出评分仍用归一化`p(Y|X,design)`。零入组成分、全晚期零与无支持观察保留失败。
当前capture/harvest作为已知技术设置，仅适用于受控验证或具有独立校准的真实场景。
真实LARRY的capture及物理孔路径尚未满足此条件，不能直接用模拟结果替代真实验证。

见[数学假设与边界](../../../../docs/research/lineage-family-hypothesis-v1.md)和
[固定验证协议](../../../../configs/lineage-family-study-v1.json)。
