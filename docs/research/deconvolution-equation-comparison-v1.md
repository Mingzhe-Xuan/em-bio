# 逐式相关工作核对与贡献边界

2026-12-08。核对对象是当前固定的 `shared_count4`，不是一个尚未实现的统一EM模型。原四个benchmark、主方法与预算不变。本文自己的公式以下列实现为准：[来源计数程序](../../src/emfm/models/count_supported_programs/mixture.py)、[程序共享幅度](../../src/emfm/models/program_profile/model.py)、[两阶段接口](../../src/emfm/evaluation/count_supported_programs/fitting.py)。外部代码使用[冻结源码清单](../../configs/external-baseline-author-sources-v1.json)及[EMixed清单](../../configs/emixed-source-v1.json)，不将不同版本或核心/完整管线混为一谈。

## 1. 统一符号与目标

基因为 \(g\)，细胞类型为 \(k\)，真实训练来源/模板为 \(d\)，程序为 \(m\)，待测样本为 \(s\)。参考 \(\phi_{gkd}>0\) 在每个类型/来源内对基因和为1；将 \(c=(k,d)\) 展平。观测 \(y_{gs}\)，\(N_s=\sum_g y_{gs}\)，\(f_{gs}=y_{gs}/N_s\)。

区分三种份额：细胞数 \(\theta_{ks}\)、面板RNA贡献 \(q_{ks}\)、内部混合坐标 \(u_{cs}\)。若每细胞面板RNA产率为 \(r_{ks}\)，则

$$
q_{ks}=\frac{r_{ks}\theta_{ks}}{\sum_jr_{js}\theta_{js}}.
$$

没有已知或可估产率时，RNA/read系数不能自动称作细胞数比例。不同方法内部过滤基因后，系数还可能对应保留子面板。当前主评测的目标和校准规则见[输入/单位审计](comparison.md)，不通过改真值使方法可比。

## 2. 来源程序：标准条件多项式混合的MAP-EM

来源计数 \(C_{gkd}\)，\(T_{gk}=\sum_d C_{gkd}\)，来源暴露 \(E_{kd}=\sum_gC_{gkd}\)，\(b_{kd}=E_{kd}/\sum_eE_{ke}\)。每个基因有一个跨类型共用的潜在分组 \(z_g\)，但其来源分配参数允许依类型变化：

$$
z_g\sim\operatorname{Cat}(\omega),\qquad
C_{gk\cdot}\mid T_{gk},z_g=m
\sim\operatorname{Multinomial}(T_{gk},\pi_{mk\cdot}).
$$

在给定类型/基因总量后比较它的来源分配形状。整数计数下是条件多项式模型；GSE的fractional working-count使用同一加权目标，不把它当作真实分子数。略去与参数无关的系数，主设置优化

$$
\mathcal L_{\rm src}=
\sum_g\log\sum_m\omega_m
 \exp\left\{\sum_{k,d}C_{gkd}\log\pi_{mkd}\right\}
+\tau\sum_{m,k,d}b_{kd}\log\pi_{mkd}
+\frac{\eta}{M}\sum_m\log\omega_m.
$$

正则项对应 \(\pi_{mk\cdot}\sim\operatorname{Dir}(1+\tau b_{k\cdot})\)、\(\omega\sim\operatorname{Dir}(1+\eta/M)\) 的MAP，而不是把Dirichlet参数直接写成伪计数却漏掉1。主设置没有启用可选的基因证据加权或零信息基因折叠。

E步与M步为

$$
R_{gm}=\frac{\omega_m\exp\{\sum_{kd}C_{gkd}\log\pi_{mkd}\}}
 {\sum_l\omega_l\exp\{\sum_{kd}C_{gkd}\log\pi_{lkd}\}},
$$

$$
\pi^{\rm new}_{mkd}=
\frac{\sum_gR_{gm}C_{gkd}+\tau b_{kd}}
 {\sum_gR_{gm}T_{gk}+\tau},\qquad
\omega_m^{\rm new}=\frac{\sum_gR_{gm}+\eta/M}{G+\eta}.
$$

这是已有有限混合模型的标准MAP-EM结构；数值单调性只属于这个来源目标，不能延伸为整个两阶段管线的统一EM收敛定理。实际随后取 \(\hat z_g=\arg\max_mR_{gm}\)，不传播完整归属不确定性。条件总量、暴露中心先验及允许的真实来源单位是具体设计；EM、Dirichlet平滑和argmax分组本身不构成原创性证明。

## 3. bulk：共享乘法幅度的条件似然与RNA读出

设 \(v_{gs}(u)=\sum_c\phi_{gc}u_{cs}\)、\(B_{mc}=\sum_{g:\hat z_g=m}\phi_{gc}\)、\(b_{ms}(u)=\sum_cB_{mc}u_{cs}\)、\(F_{ms}=\sum_{g:\hat z_g=m}f_{gs}\)。给每个程序一个非负幅度：

$$
p_{gs}=a_{\hat z_g,s}v_{gs}(u),\quad
\sum_ma_{ms}b_{ms}(u)=1,\quad u_s\in\Delta.
$$

固定 \(u\) 后，多项式似然的最优幅度为

$$
\hat a_{ms}=\frac{F_{ms}}{b_{ms}(u)}.
$$

\(F_{ms}=0\)时取边界幅度0，采用 \(0\log0=0\)。代回目标并略去与 \(u\) 无关的 \(\sum_mF_{ms}\log F_{ms}\)，得到代码实际最小化的

$$
\mathcal J_s(u)=-\sum_gf_{gs}\log v_{gs}(u)
+\sum_mF_{ms}\log b_{ms}(u).
$$

它也等价于给定各程序观测总量的条件多项式目标。各成分受幅度改变后的RNA产率为 \(Z_{cs}=\sum_m\hat a_{ms}B_{mc}\)，因此

$$
q_{ks}=\sum_{c:k(c)=k}u_{cs}Z_{cs},\qquad
\sum_cu_{cs}Z_{cs}=1.
$$

不能直接报告 \(\sum_{c:k(c)=k}u_{cs}\) 作为响应后RNA贡献。主bulk求解用三个固定起点的SLSQP、驻点及局部RNA目标诊断；它不是来源EM的下一次M步，也没有全局最优保证。

M1时 \(b_1=F_1=a_1=Z_c=1\)，回到相同参考成分的标准多项式混合。每基因单独一组时，条件概率恒为1，组成信息被完全条件化掉。剖面化、条件似然和这一乘法模型本身也不作为独立发明。

## 4. EMixed：基本RNA混合与读数分配已有

EMixed论文§2.1的RNA分支为 \(y_s\sim\operatorname{Mult}(N_s,A\theta_s)\)，列归一化参考 \(A\) 固定。RNA-only的E步为 \(H_{gks}=y_{gs}A_{gk}\theta_{ks}/\sum_jA_{gj}\theta_{js}\)，M步为 \(\theta_{ks}^{\rm new}=\sum_gH_{gks}/N_s\)。我们的M1端点与同参考/同产率下的基础混合共享此结构；多参考与程序幅度是额外设置。原论文还讨论RNA产率校正和单模态后融合，本文没有复现其双模态实验。[原论文§2.1–2.3](https://jds-online.org/journal/JDS/article/1416/file/pdf)

固定R核心 `739456c597ca6a2902e295ed7e7ad4283d1ce03a` 的 `EM_deconv(omega=0)` 实现上述RNA分配；本项目没有编辑作者函数。其 `cell_size` 形参在该固定函数体内未使用，外部校正与同预算校准必须明示，不能把版本实现差异包装成算法贡献。[固定作者核心](https://github.com/manqicai/EMixed/blob/739456c597ca6a2902e295ed7e7ad4283d1ce03a/R/EM_algo.R)、[既有审计](emixed-audit.md)

## 5. BLEND：raw_free已处于相同多参考凸包家族

BLEND的生成概率可写为

$$
p_{gs}=\sum_k\mu_{ks}\sum_d\psi_{kds}\phi_{gkd},
\quad \mu_s\in\Delta,\quad\psi_{k\cdot s}\in\Delta.
$$

其论文§4.2同时给出类型和参考来源潜变量、Gibbs及EM-MAP估计。[BLEND v1方法](https://pmc.ncbi.nlm.nih.gov/articles/PMC11326155/)

令 \(u_{kds}=\mu_{ks}\psi_{kds}\)，则 \(u\in\Delta\)；反向令 \(\mu_{ks}=\sum_du_{kds}\)，对正 \(\mu\) 取 \(\psi_{kds}=u_{kds}/\mu_{ks}\)，零质量类型的 \(\psi\) 任取单纯形。因此**固定相同参考/面板、去掉先验和具体数值门槛时，raw_free与BLEND上述混合分布集合相同**。这个等价不表示默认实现/估计结果相同，也不覆盖其先验、原生过滤和mixSQP管线。

固定 `4ffb1f38c5d0ff4b33740d78b55b14876d4106fd` 的 `compute_U_n` 按 \(y_g\mu_k\psi_{kd}\phi_{gkd}/p_g\) 分配RNA；`BLEND_EMMAP` 用带先验的期望计数更新。故“多参考凸包＋EM”不能作为我们的新贡献。本文额外共享程序幅度可将类型谱倾斜到既有参考凸包之外，但只有控制实验和真实比较能说明这种自由度何时有用。[固定R核心](https://github.com/Penghuihuang2000/BLEND/blob/4ffb1f38c5d0ff4b33740d78b55b14876d4106fd/R/BLEND_EMMAP.R)、[分配核心](https://github.com/Penghuihuang2000/BLEND/blob/4ffb1f38c5d0ff4b33740d78b55b14876d4106fd/src/code.cpp)

## 6. BayesPrism与BLADE：表达适配和组成联合推断已有

BayesPrism的初始读数分配仍基于归一化状态参考 \(\phi\) 与混合份额，随后更新参考并重新推断份额；不是永远固定签名的简单EM。固定 `19052052a6f30833b27e2148294459b0ba2f923e` 的 `run.prism` 默认先运行Gibbs，再 `updateReference` 和最终Gibbs。论文还包含表达程序分析模块，不能声称“以前的方法不能学习程序”。本文基线调用的是解卷积最终theta。[原论文](https://doi.org/10.1038/s43018-022-00356-3)、[固定执行路径](https://github.com/Danko-Lab/BayesPrism/blob/19052052a6f30833b27e2148294459b0ba2f923e/BayesPrism/R/run_prism.R)

BLADE建模 \(y_{gs}=\sum_k\theta_{ks}x_{gks}+\epsilon_{gs}\)，类型表达 \(x_{gks}\) 为log-normal随机变量，用单细胞统计确定层级先验并进行collapsed variational inference。它同时估计类型表达和组成；本文的少量共享乘法幅度则是更强的结构约束，不是首次允许表达改变。[BLADE方法](https://pmc.ncbi.nlm.nih.gov/articles/PMC8528834/)、[固定作者实现](https://github.com/tgac-vumc/BLADE/blob/56acec2cbcfc20804187c2a95dc99e3aed0debba/Deconvolution/BLADE.py)

**新增的BayesPrism单位风险。** 固定 `new.prism` 默认过滤高表达bulk outlier及来源零支持基因，再在交集面板归一化参考。因此最终theta对应其模型面板；现有原适配器直接返回它，尚未显式恢复原完整面板RNA。原3735设置保留，但不能将其未来原生系数无说明写入主表原目标。应另外报告完整面板读出，保留原生输出、被删除观测RNA量和明确的来源保留RNA份额迁移假设；更新后的参考并不保证该迁移假设。[固定构造函数](https://github.com/Danko-Lab/BayesPrism/blob/19052052a6f30833b27e2148294459b0ba2f923e/BayesPrism/R/new_prism.R)

BLADE的筛选面板问题已在[原读出审计](comparison.md)单独记录。现已另实现可选 `bayesprism-full-rna`：保留作者最终theta与实际选中基因，按作者原始计数先按类型汇总的约定计算保留RNA份额；源份额转移不由参考更新或平滑保证。该设置尚待真实Slurm验收。跨面板读出与细胞/RNA产率转换是可比性要求，不是新估计模型。

## 7. RNA-Sieve与MEAD：参考不确定性也不是空白

RNA-Sieve利用参考均值/方差/实际来源数，联合估计混合系数、样本细胞数尺度和均值谱。其渐近正态复合似然同时约束参考和bulk，而非精确的固定签名多项式。[原论文](https://genome.cshlp.org/highwire_display/entity_view/node/1057368/full)

例如固定 `1b9def7b76e0c9747b6495bd6305a4360ab1fcda` 的 `compute_full_likelihood`，在代码参数化下略去常数/公共因子，包含

$$
\sum_{gk}\frac{m_k}{S_{gk}}(\phi_{gk}-\bar\phi_{gk})^2
+\sum_{gs}\frac{n_s}{V_{gs}}\left[(\phi\alpha_s)_g-y_{gs}/n_s\right]^2
+\sum_{gs}\log(n_sV_{gs}),
$$

其中 \(V_{gs}=\sum_k\alpha_{ks}(S_{gk}+\phi_{gk}^2)-(\sum_k\alpha_{ks}\phi_{gk})^2\)；实现还有数值clip，不能把此简式当完整数值算法。当前RNA读出另以推断的类型表达总量校正原生cell系数。[固定helper](https://github.com/songlab-cal/rna-sieve/blob/1b9def7b76e0c9747b6495bd6305a4360ab1fcda/rnasieve/helper.py)、[当前适配](../../src/emfm/evaluation/external_baselines/advanced.py)

MEAD的固定点估计源码包含测量误差校正矩阵 \(Q=X^TWX-\lambda\sum_gw_gV_g\)，原默认非QP分支先算 \(Q^{-1}X^TWy\)、截去负值并归一化。其原生权重及方差推断另有假设和流程；不能用本文来源计数似然就宣称首次考虑参考不确定性或基因相关。[固定MEAD点估计](https://github.com/DongyueXie/MEAD/blob/d66fa10491fb86de720a173e64b5cb26eeeefcd7/R/estimation_func.R)、[原论文](https://pmc.ncbi.nlm.nih.gov/articles/PMC12002418/)

## 8. 最需要检验的连接：来源分组不保证共同bulk幅度

来源模型中的 \(\pi_{mkd}\) 可以随类型任意变化；bulk幅度 \(a_{ms}\) 则跨类型共用。这是额外可证伪的建模假设，不能由来源EM单调性或富集结果推出。

一个必要条件说明两者的距离。若训练来源也确实由共同程序幅度 \(A_{md}>0\) 与任意类型/来源暴露 \(L_{kd}>0\) 生成，那么条件来源概率应满足

$$
\pi_{mkd}=\frac{L_{kd}A_{md}}{\sum_eL_{ke}A_{me}}.
$$

因此任意两程序和两来源的交叉比

$$
\frac{\pi_{mkd}\pi_{m'kd'}}{\pi_{mkd'}\pi_{m'kd}}
=\frac{A_{md}A_{m'd'}}{A_{md'}A_{m'd}}
$$

必须与类型 \(k\) 无关。当前无约束 \(\pi\) 并未强制它。举例，两类型分别取程序来源分布 \(([.8,.2],[.2,.8])\) 和 \(([.6,.4],[.4,.6])\)，交叉比为16与2.25：都是合法来源程序，却不能由该共同幅度解释。这个代数反例不证明实测数据必然如此，也不建立新的通用可辨识定理。

这正是[固定组成机制实验](deconvolution-biology-capacity-robustness-v1.md)需要独立留出IFN响应、类型特异响应和程序内冲突的原因。模型内控制只检查实现；真实来源半集稳定性和[功能描述](deconvolution-program-evidence-results-v1.md)分别提供其他证据。来源预测较好、通路富集和比例准确不能相互替代。

## 9. 当前可以主张与仍不能主张的贡献

| 问题 | 当前可具体描述的设计 | 原创性/证据边界 |
|---|---|---|
| 参考中哪些基因允许共同变化 | 按真实来源条件分配计数学共享基因分组，用类型特异来源谱及暴露中心先验 | 标准混合MAP-EM；不同于原始表达量聚类，但非已证明独创算法 |
| 如何减少协调偏移对组成的干扰 | 在同一固定参考成分上剖面化程序共享幅度，保留响应后RNA读出 | 共有幅度是额外假设；剖面化/多参考本身已有，需直接机制与近邻比较 |
| 如何防止只多了自由度 | 同大小随机组、完整M网格、来源留出/稳定性、独立响应及失败控制 | 已有部分真实结果；额外seed、深度及完整扰动曲线尚未完成 |
| 是否解决了参考失配 | 主评测同条件跨供体，另做明确的control→IFN机制诊断 | 不能写已广泛解决跨条件失配，也不能据尚未完成近邻/FM比较声称领先 |
| 是否端到端统一EM | 来源MAP-EM后接硬分组、bulk剖面估计和原校准 | 两阶段插件估计，不传播所有不确定性，暂无统一目标/全流程CI证明 |

这份核对完成了当前六类统计近邻的目标/参数/读出对应，未证明全领域不存在同构方法，也不建立顶会级原创性结论。后续若改变来源约束、软归属传播或统计方法，必须作为新的可选设置，保留当前主实现并接受相同原划分/信息预算的消融。
