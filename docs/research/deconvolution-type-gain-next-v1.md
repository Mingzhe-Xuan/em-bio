# 下一可选假设：同一活动对不同细胞类型有不同影响

状态更新：来源阶段已实现并完成原全部来源检验，见
[完整结果](deconvolution-type-gain-source-results-v1.md)。Baron有支持，Kang/
CellBench不能稳定胜过共同增益，GSE不可检验；暂不推广为统一query模型。
下文保留原始候选推导，作为可选假设与消融记录。

这是[单位证据近似失败](deconvolution-source-unit-programs-results-v1.md)之后的
待检验方向，尚未实现，不覆盖旧方法，不宣称多因子log-linear或EM原创。

## 为什么需要改变bulk模型

当前源计数程序保存每个程序、类型、来源的响应，允许不同类型相反。
但bulk只使用硬gene分组，其同一程序幅度对所有类型相同。这个约束
可能把“同一刺激对T细胞和单核细胞影响不同”误解成类型比例变化。
这是假设，既有源预测与bulk精度分歧尚不能证明它是真因。

另一个极端——每个类型/程序的RNA量完全独立——已经在Kang产生真实
近等价比例见证；硬来源范围也不能可靠覆盖新供体。因此候选应使用
来源支持的响应耦合，保持少量共享活动，而非任意增加query自由度。

## 一个具体的待检验模型

令j=(k,d)是原类型/模板，R_gj为原始正归一参考，m(g)为冻结来源程序。
对程序活动a_l，设已由source确定的类型响应basis B_gjl；例如同一程序
在类型k的增益b_kl可正、可负，背景程序的basis为0。定义

phi_gj(a) = R_gj exp(sum_l B_gjl a_l) / Z_j(a)，
Z_j(a) = sum_h R_hj exp(sum_l B_hjl a_l)，
p_g = sum_j q_j phi_gj(a)，q_j>=0，sum_j q_j=1。

原目标类型RNA份额为sum_{j:type(j)=k}q_j。这些是**响应之后**的RNA份额，
不误用归一化前的参数。整数query给出proper multinomial/count likelihood；
GSE fractional仍需明确working score。原参考与gene全留，native校准不变。

这里“共享”的是活动a，类型响应B可以不同；活动数保持原程序数量级。
共同增益B不依赖类型时，恢复共同程序幅度模型的正内部参数化；零幅度
边界的闭包、数值分离和原模型重放必须单独检查，不能直接假定一致。
不能使用query真实类型表达来估计B。

## EM能做什么

E步 n_gj = y_g q_j phi_gj / p_g；N_j=sum_g n_gj。
M步 q_j=N_j/sum_g y_g，活动更新最大化

Q(a)=sum_gj n_gj sum_l B_gjl a_l - sum_j N_j log Z_j(a)。

对固定来源basis，这是concave的低维问题：Hessian为负的、按N_j加权的
basis covariance之和。可求一阶/二阶条件，并和同族直接优化比较成本、
单调性和RNA读出。联合(q,a)仍可能非凸，不可声称全局解或自动可识别。
无界活动/分离、来源近共线和模板冗余必须显式报告，不能靠任意硬范围
消除歧义后称数据识别；必要时沿用实际近等价RNA见证的思路检查。

## 最先需要验证的来源假设

基于实际source/type的程序计数，拟合程序mass的type-specific log-odds
响应是否能由少量共同source活动解释。可用rank-one起始假设，但应拟合
相应source count criterion，不能把无噪log-ratio的SVD当完整统计模型。
background、尺度和符号gauge要明确；missing type/source不作duplicate
padding为证据；真实共同生物/技术条件才可对齐。

源A学习增益和活动，源B只评分及测得的depth offset，不使用B重新学习
增益。沿用原panel和原来源分割，不称完全nested gene selection。需同时
比较全同增益、类型增益置乱和更多独立活动；如果置乱更好或共享驱动
不能预测独立来源，就否定该假设。技术replicate编号不能自动解释为
共享生物驱动；GSE是否有足够信息是待审查条件，不能伪造配对。

只有来源机制可行，才在原四组全部fold测RNA/原native目标；不换bench，
不因某组分数好才打开一个分支。控制组应隔离分组、增益关系和优化器。

本仓库已有单一共享响应、coherent source context和共同gene context。
因此增加几个活动不自动构成顶会贡献。需要证明明确的耦合假设保留了
实质生物信息、改善原目标、控制不可识别性，并审查既有联合表达模型。
如果此模型与旧方法重合或来源不支持，应停止该候选，继续提出别的
解卷积统计假设；现阶段没有论文新颖性或收益结论。
