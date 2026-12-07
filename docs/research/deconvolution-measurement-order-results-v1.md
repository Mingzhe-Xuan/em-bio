# 测量顺序假设：校准验证及原任务评测

状态：原8fold校准及CellBench完整query已完成。非线性power未改善CellBench
比例精度；同信息线性MLE只有小幅改善。GSE首轮因优化器中间点接口问题
中止，修正后将以独立运行补全；不能把该中止作为生物机制负证据。

动机、模型及识别边界见[原方案](deconvolution-measurement-order-next-v1.md)。
所有设置独立可关闭，旧count/source-program实现和默认不变。

## 已完成的校准检验

Slurm3683，实际源码`51b3a6ce8146dc69b1f0c9f78a549aff609d9f9b`，exit0，
2026-12-07 13:37:13Z至13:37:20Z。1CPU/8GB，生产者计时6.65秒，无新包/GPU。
七个输出文件共62,375字节已通过SFTP临时文件和完整SHA-256核对采用。
原cache完整验证；全部8fold，mixture 1拟合、mixture 2评分，query计数与
标签不参与统计。每个划分的两种MLE均达到事前梯度驻点标准。

|方法|合格fold|等well、等fold验证NLL|
|---|---:|---:|
|未校准线性|8/8|8.0810318853|
|同标签线性yield-MLE|8/8|8.0798218072|
|power+yield-MLE|8/8|8.0797061227|
|平衡anchor的普通gene-bias控制|8/8|8.0852179479|

power相对matched linear胜5/8，平均差−0.0001156844848167，幅度很小。
CEL-seq2四个beta分别0.9909650、0.9932411、0.9981475、1.0076055，接近线性；
SORT-seq分别1.0658727、1.0668278、1.0610061、1.4252573。顺序为held输入量
3.75/7.5/15/30pg。所有beta在固定R下的局部条件信息检查合格，但跨fold
变化不能当独立生物重复，也不能假定共享power一定可迁移到新RNA量。

gene-bias控制没有在该验证上获益，但它与power的参数量不同；这不是
排除所有基因偏差或证明特定UMI物理机制。模型改善的主要部分来自类型
yield的似然校准，不能把这部分归于非线性，也不保证比例误差改善。

## 接下来的比例误差检验

见[单独固定协议](../../configs/deconvolution-measurement-order-query-v1.json)。
仍用原CellBench8fold和GSE6fold，所有原genes/reference/calibration/target。
现在使用原任务规定的完整训练校准角色，不增加label budget。三种方法：
旧count EM/SQUAREM加原mean/log-ratio校准；同信息线性yield-MLE；power-MLE。
先完成校准及预测，最后才使用query真值计算原equal-composition/equal-fold
RMSE。旧pooled-count精度必须完整复现，不能按新测试分数选family或删fold。

每个query使用对称多start SLSQP、simplex可行性及事前first-order residual。
非线性情况下这个残差不提供全局最优保证；该方法不是EM更新。GSE是
fractional表达working score、目标为nominal cell fraction；CellBench目标为
RNA mass。二者不能混称同一RNA计数似然或同一生物重复层次。

## CellBench完整query结果

Slurm3684/源码`76d865bde77f6748b86f8ea0364f7be7e02a783e`，exit0，原8/8fold
全部方法合格；原pooled-count RMSE完整复现。七文件136,890字节完整SFTP/
SHA采用。所有原query保留，无根据测试分数选beta或方法。

|方法|RMSE|本轮校准加query时间（秒）|
|---|---:|---:|
|旧count EM/SQUAREM加原校准|0.0761697203743|2.4431|
|同标签线性yield-MLE|0.0759355567261|78.9029|
|power+yield-MLE|0.0772105615854|79.3669|

这里新方法采用四start SLSQP，旧count采用既有SQUAREM；旧计时的缓存
重用可能在跨fold汇总中重复列示。不能当同优化器或完整FM成本比较。
关键结果是：source/anchor NLL小幅改善不保证新组成的比例精度；power
没有超过同信息线性子模型。不能只挑CEL-seq2或获益fold挽救主结论。

## GSE首轮实现失败及修复原则

3685/同源码exit1，在第二fold的SLSQP中间点调用严格simplex概率接口时
中止。约束优化器会试探尚未满足和为1的点，这不等于最终解不可行。
修复使用观测概率关于非负theta的精确零次齐次延拓：优化器内部归一化
theta，同时保留原坐标的链式梯度。物理概率接口、最终可行性和事前
stationarity标准不放宽；另测尺度不变性、梯度反比缩放及物理接口仍拒绝
非simplex输入。首轮失败输出不覆盖，新运行需要完整六fold和原基线复现。

原四组既有count方案仍只有2/4胜强统计基线，不能把线性MLE的Cell小幅
收益拼上其他方法的获益组，称统一新方法多数胜出。强FM全面替代、完整
cold/warm成本与顶会创新性仍未达成。power mean、MLE和多start不是原创声明。
