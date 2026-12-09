# 新增强统计近邻：完整分母、原生单位与实际结果

以下结果均采用原3688输入、同一原面板与全部16/4/8/6划分；Kang/Baron不增加真实混合标签，技术任务保留原校准。低RMSE为好，未合格/不适用的任务没有成功子集均值。原主方法M4和所有旧基线行保持。

| 方法 | Kang | Baron | CellBench | GSE220605 |
|---|---:|---:|---:|---:|
| BLEND原生默认mixSQP＋原面板RNA读出 | 0.073142 | 0.025772 | 0.082333 | 0.057858 |
| BLEND原生EMMAP＋原面板RNA读出 | 0.073093 | 0.025664 | 0.079280 | 0.027311 |
| BayesPrism原生默认管线＋源保留RNA转移读出 | 0.054993 | 0.047624 | 0.071374 | 0.017332 |
| MEAD原生预处理/vashr权重＋原面板RNA读出 | 0.042280 | 0.086235 | 不适用（真实供体要求） | 不适用（真实供体要求） |
| BLADE原作者预算＋源保留RNA转移读出 | 0.192259 | 0.077493 | 不完整（0/8；运行环境） | 不完整（0/6；运行环境） |
| DCQ原生系数正部归一化任务适配＋原校准 | 0.137989 | 0.094673 | 0.237247 | 0.127708 |

## 与核心问题最接近的比较

BLEND默认管线使用未经修改的作者原生gene filter和mixSQP；类型内参考混合权重参与过滤面板到原面板RNA的转换，假设来源的完整类型/参考表达谱可迁移。该假设不是生物学恒等式。3965完整34/34合格；M4在四个任务的RMSE点估计均更低。这是当前所测输入/预算/读出下的比较，不代表所有BLEND配置。EMMAP也已完整34/34，四项分数单列；M4只在其中三项较低，CellBench略高。独立全产物审计、全部配对效应及原单位图见[EMMAP完整报告](deconvolution-blend-emmap-results-v1.md)。

MEAD权重管线使用未经修改的默认来源过滤、MEAD_getX的vashr权重和MEAD_est点估计；calc_var=FALSE只关闭原生区间计算。其过滤后系数按来源类型保留RNA份额外推到原面板，依赖保留质量可迁移假设。Kang/Baron20/20合格，M4两项点误差均更低；技术参考不具有所需的匹配真实生物供体，因此不伪造供体凑数。原均匀权重点核心四任务结果仍保留为不同设置，不能混写为完整MEAD。

BLADE3709按原作者Framework默认网格和重复完成全部34折遍历，生物20/20合格，技术14折因BrokenProcessPool/反序列化错误未合格；这是运行问题，不是方法在技术任务上的败绩。原生ExpF细胞系数乘后验lognormal表达质量得到的是作者过滤面板RNA贡献，不能直接当作原完整面板目标。3724按来源类型平均CPM记录保留质量；3966不重拟合，只将完整父输出按此来源保留质量外推，保留原校准与全部资格标记。Kang/Baron点误差均高于M4；尚不能在技术两项上比较。保留原native系数、原条件RNA读出、源审计及转换后读出，不能按分数择优隐藏。

## DCQ的估计对象差异

原生DCQ输出是相对丰度变化，3733的34折均明确记录NativeReadoutError并保留原系数，不能当作不收敛或错误预测。另列3734正部截断并归一化到simplex的任务适配，保留作者默认参数、技术任务原校准，34/34合格。该适配分数高于M4，不表示DCQ的原相对变化问题已被本文解决，也不是原生绝对细胞比例基线。

## 依赖恢复与完整证据

原114个R资源按固定清单/发布者SHA校验，任务私有R及Bayes/weighted/BLEND闭包实际安装和namespace验收通过。BLEND3736/3737完整失败发生在Rcpp运行时链接缺少BLAS/LAPACK开发别名；原失败保留。使用原已固定的同版3.10.0共享库字节，经原deb逐项核验后仅设置任务R_MAKEVARS_USER和独立TMPDIR；3964/3965沿用原源码、数据、预算和读出，没有更换作者算法。环境失败不作为准确率比较。

已采用23份小型记录；服务器端全部生产者产物SHA验证，SFTP临时文件全SHA核对后改正式名。作业/源码与完整manifest：

- DCQ原生系数正部归一化任务适配＋原校准：作业3734，源码b0e87658497951a06b1bcec94777d2cacda01048，manifest SHA 64df06c0eb80abb4f3ab9876868689e1952704edbb95a9c8d7b2b768eccc830f；[采用记录](../../results/native-task-records/20261209_dcq_positive/3734)。
- MEAD原生预处理/vashr权重＋原面板RNA读出：作业3738，源码b0e87658497951a06b1bcec94777d2cacda01048，manifest SHA c4c74af85bce49b7774d765e950fcd7f4d2f81fccbd42323af29d30200e14cf4；[采用记录](../../results/native-task-records/20261209_completion_full/3738)。
- BLEND原生默认mixSQP＋原面板RNA读出：作业3965，源码b0e87658497951a06b1bcec94777d2cacda01048，manifest SHA 9b3e7b77be1900223f7ff09e7b8e073f9bd519d0a5300f0024d3ec3fb810bff1；[采用记录](../../results/native-task-records/20261209_completion_full/3965)。
- BLADE原作者预算＋源保留RNA转移读出：作业3966，源码44dc70d749853dc7594a948e28b31ec2d25c39f9，manifest SHA 0e8278a8505d3a53870f5587de266f0a2b9e0bfba01b3559cd30ecc9267b7d13；[采用记录](../../results/native-task-records/20261209_completion_full/3966)。

BayesPrism原生子面板与完整面板外推仍是两个输出设置；3810已完成原34/34划分，并由3987核验全部父产物及四宏分数后采用。M4三项点误差较低、CellBench较高；后者BayesPrism的0.071374低于此前主表其他外部行。Kang/Baron固定预测范围为负、CellBench为正、GSE跨零；[完整报告](deconvolution-bayesprism-results-v1.md)明确来源保留RNA转移假设、原生theta边界及全部24份采用文件。MuSiC2需要多条件批量bulk输入，原单查询/同条件Kang不满足直接原生比较，未人为复制查询或改benchmark。CIBERSORT因用户未提供授权脚本仍保持许可缺口。

本报告的时间字段属于历史实际运行记录，不是公平效率测量。公平计时另冻结原Kang/Baron首折、相同12CPU和单GPU预算、完整来源/HPO/适配成本及预测重放；不从844与754等不同调用量构造速度倍数。新增四设置的[原单位配对及固定预测权重敏感性](deconvolution-paired-strong-results-v1.md)已完成16项中的12项，4技术缺口保持为空；BLEND在Baron/GSE范围为负、Kang/CellBench跨零，完整正反结果同时报告。该分析未重拟合参考；[全流程有限参考删除](deconvolution-reference-uncertainty-results-v1.md)现已覆盖EMixed及两种BLEND，但不能推广到本表所有方法。

新增EMMAP3964已由3999在Slurm核验每个父产物并完成四组宏分数重放；23份小记录与4PNG均经SFTP-SHA及视觉验收。3964完整manifest SHA8978b73d2ece24ce8e757a904f8d46996833bf4837bed5755811b01852c2274b；代码与原输入预算保持。计入BayesPrism后当前为52项/43完整，重复的EMMAP效应仅计一次。BLADE诊断4000已定位两类并行故障，成功组件4011完整87/87并经全SHA/SFTP采用后，4000/4001精确停止且文件保留；独立原预算完整34划分4016及RNA读出4017已提交。旧0/8、0/6技术失败和原3709/3966结果保持，组件及软件探针均不作为准确率；详见[诊断报告](deconvolution-blade-runtime-diagnostic-v1.md)。
