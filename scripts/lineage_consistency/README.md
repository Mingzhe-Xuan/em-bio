# 共同传播诊断的固定有限样本实验

`run_study.py`只在Slurm运行，严格检查提交源码与任务持久目录；既有诊断实现不改动。
读取[冻结协议](../../configs/lineage-consistency-study-v1.json)，完整校验两个父运行的所有产物，
只把`observations.py`加载的observed_0/observed_1传给诊断。
父temporal索引没有case/克隆数，必须由唯一的corrected-union记录恢复描述字段，不能从文件名猜。

130个固定数据集/读出：原50组+上一轮40组均为共同算子零假设；新增40组用于对比
克隆隐属性与初始大小相关/独立。旧单向/时变A控制不继承为本检验的备择。
所有运行只使用预定第一个时间对，c=0/1/4，199次bootstrap，alpha=.05；不按结果挑参数。

`memory.py`用原Gillespie事件函数生成两种克隆属性的后代，独立外生取样。
两种关联模式具有相同初始大小/状态/属性的边缘分布，只改变属性与大小的联合关系。
这是不同种子的独立数据集，不强制经验总数相同，也不声称真实细胞一定有这种隐属性。
保存actual/regime供生成审计，但诊断reader不读取这些字段。
细胞/事件上限失败不截断、不重抽；保存失败文件和计划读出分母。

沿用已记录的隔离科学计算环境，不新增依赖。示例在仓库根目录经Slurm入口执行：

```bash
python scripts/lineage_consistency/run_study.py \
  --temporal-input /TASKROOT/runs/lineage-temporal-finite/lineage_temporal_20261206_v1 \
  --bounded-input /TASKROOT/runs/lineage-bounded-study/lineage_bounded_study_20261206_v1 \
  --storage-root /TASKROOT --run-id lineage_consistency_study_20261206_v1 \
  --expected-source SUBMITTED_COMMIT
```

输出为完整attempts/datasets/summary/config/input-receipt/完成SHA清单、新NPZ或资源失败收据。
所有数组处理和批量hash均在Slurm；SFTP按临时文件/续传/完整SHA收回。
五重复/条件属于先导，报告误报和检出数及所有失败；不认证有限样本水平、不定位生物机制。
设计理由见[研究说明](../../docs/research/lineage-consistency-study-v1.md)。
