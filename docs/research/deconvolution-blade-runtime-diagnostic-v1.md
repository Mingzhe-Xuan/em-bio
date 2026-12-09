# BLADE 技术任务的并行进程故障诊断

2026-12-09。这是运行故障的诊断快照，不是新的完整准确率结果。原3709/3966基线、生物20/20合格和技术0/8、0/6缺口均保留；不能把运行失败计作本文方法胜出。

## 已观察到的错误

按原作者预算重放的4000，在首个技术折`cellbench_20`（`celseq2_heldpg_3p75`）再次产生`BrokenProcessPool`。完整异常链显示，错误发生于作者`Framework`调用`SVR_Initialization`的并行任务读取阶段；joblib加载临时NumPy内存映射数组时抛出`ValueError: mmap length is greater than file size`。该错误发生在此折的完整Framework网格优化之前。

因此，当前证据指向临时映射数组读取失败，不能仅凭外层异常认定作者对象不可序列化。现有记录也没有证明是哪种文件系统、竞争或其他原因造成了文件长度不一致，不能推断其余全部技术折的内层错误都相同。

后续第二个技术折`cellbench_21`（`celseq2_heldpg_7p5`）出现不同的失败位置：其完整异常链位于原生`Framework`的网格优化并行调用，外层为`TerminatedWorkerError`，工作进程退出码为1。对应stdout保存了工作进程启动时的内层错误：在`_SemLock._rebuild`重建同步对象时抛出`FileNotFoundError`。这条进程启动记录与首折的数组映射错误分别保留；是否有共同上游原因仍未知，不能仅凭通用外层提示归因为OOM或段错误。

该折原输入为14,777基因、118个来源测量、72个原校准观测和15个评估观测，共87个查询。原source-only正log方差规则保留13,514基因，作者并行数仍为12。来源是技术RNA测量，不作为独立生物细胞或供体描述。诊断不改变输入或增加比例标签。

## 可选传递设置与验收范围

新增的`run.py --blade-in-memory-joblib`用joblib的`max_nbytes=None`关闭自动数组内存映射，保留原backend选择、12个worker、来源/查询、作者网格、重启、随机种子规则和RNA读出；默认设置不变。该设置由[joblib 1.6文档](https://joblib.readthedocs.io/en/stable/generated/joblib.parallel_config.html)说明，可能增加进程内存需求。它针对观察到的失败路径，不证明根因已排除，也不保证完整算法可以完成。

20项相关软件测试已通过，包括大于1MiB数组实际传入子进程、无memmap且字节相同、上下文退出、原参数传递及原默认评估回归。这些软件测试不代替真实技术数据的验证。

4011另对上述**全部87个原查询和13,514个原有效基因**调用未修改的作者SVR初始化，保留三个原nu候选和12个worker；采用同一原解释器，Slurm申请12CPU、11GiB、2小时。诊断不读取评估比例，不运行Framework网格/最终重启，不产生解卷积准确率。提交记录只能证明已提交，尚未采用完整诊断结果；即使组件通过，也仍需原完整划分的后续验证。

第二折的失败进一步说明必须区分SVR初始化和后续Framework优化。关闭数组自动映射针对首个已观察到的路径，当前没有证据证明它也消除了同步对象重建问题。后续验收需要包含原作者网格与最终重启的完整Framework，并覆盖原完整划分；不能凭SVR组件通过填入BLADE准确率。

原完整BLADE比较的预算没有被此组件诊断替代；旧失败、4000重放及4001完整父运行后读出请求均保留。后续若采用新传递设置，必须使用新运行目录并明确标注，不能将未完成或成功子集加入主表。

## 证据身份

| 记录 | 固定身份 |
|---|---|
| 4000运行源码 | `55f7feef2213a53fb4dc4cb9ad69f11b4c1d9f59` |
| 原BLADE作者版本 | `56acec2cbcfc20804187c2a95dc99e3aed0debba` |
| 作者BLADE.py SHA256 | `0bb500c7f3ab66f47928cbdba6c7e831bd882031eb90e3db9c83fee2633e6657` |
| 首个错误链快照 SHA256 | `85be70af3c9e5131c66bcb587ca25a29cb4e5802f0af860fe9974d1d8ed8ca86` |
| 第二折HPO错误链 SHA256 | `4b5b301cee9da522220d6332ec8ddb620d4a06e7b1b3f1932f91a779e26a6a4a` |
| 第二折工作进程启动快照 SHA256 | `f5a993295be8e5186bff45b7204c7aa8d04dbccff78905cdb2c08875583c52e4` |
| 运行config快照 SHA256 | `b101be0661d90cdb85a93474b9d8932c8710db620681af7b829bb51e90af222c` |
| 可选传递与SVR诊断源码 | `c4981051ea6783df9853be71ad2d711ec8b25258` |

四份小型诊断快照经SFTP临时文件及全SHA校验保留在本地忽略的`results/native-task-records/20261209_blade_memmap_diagnostic/4000/`。第二折完整错误链为2,874字节，工作进程stdout快照为762字节，来自原stdout字节区间[6821,7583)；各自的采用记录保留范围与SHA。这是单文件诊断采用，**没有**声称未结束的4000已通过完整父产物审计。完整原基线和RNA单位仍见[强近邻报告](deconvolution-strong-baselines-results-v1.md)，新入口及限制见[运行说明](../../scripts/external_baselines/README.md)。
