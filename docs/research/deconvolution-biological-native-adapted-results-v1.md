# Kang / Baron：完整原预算LoRA及伪混合监督结果

四个完整适配已各完成原Kang16个、Baron4个案例；3960在所有生产者、原预算、输入、原生加载、冻结基座及检查点门槛通过后独立只读评分。所有28项模型×固定读出×数据集宏RMSE均完整，5份评分/状态文件已SFTP全SHA采用。主表5.1因此补齐剩余10个生物数据单元格，原主方法与技术任务成绩保持。

## 标签、原生输入与预算

仍使用原面板和供体×类型参考池。内层整位留出来源供体，查询标签为NaN；仅来源类型标签和来源生成的已知RNA份额用于训练/选择，不增加真实混合验证或校准标签。生成的RNA/read份额与原生物任务目标一致，采用恒等校准。原生编码、全宽特征与保存读出均经重放；State继续明确采用已披露的窄实测面板适配，不补未测零基因。

- State100M/600M：rank8，6个ridge强度，3×3适配/预测头学习率，1/5/25/100步及零步，共37个选择检查点。每个候选与最终拟合重置；原raw-score MSE和simplex读出保持，冻结基座不变。
- Geneformer V1/癌症104M：每阶段1024条来源合成，原纯参考配额、Dirichlet 0.2/1/5和至少2个真实参考池规则保持。每个固定原生视图均使用128/512宽度及100/500/2000步的6个MLP候选；内层与最终来源集合分别生成，不混入查询或留出来源。
- 所有原案例、固定视图及训练内选择结果均保留。不能看到查询分数后选择更有利视图，也不将诊断或较弱冻结NNLS替代这些适配。

## 全部固定读出与训练内选择

数值为服务器已计算的原宏RMSE，越低越好。`native-inner-selected`仅按允许的内层纯来源选择，不是查询上的最优视图；State的`native-frozen-ridge`是LoRA中的线性冻结控制，不替换另报的较强冻结视图/核选择。

| 适配 | 原固定读出 | Kang，16/16 | Baron，4/4 |
|---|---|---:|---:|
| State600M LoRA | native-frozen-ridge | 0.17200463 | 0.14901447 |
| State600M LoRA | native-inner-selected | 0.17107372 | 0.16592510 |
| State100M LoRA | native-frozen-ridge | 0.14999715 | 0.12494873 |
| State100M LoRA | native-inner-selected | 0.14615833 | 0.14350857 |
| Geneformer V1伪混合MLP | concatenated-native-views | 0.10845997 | 0.11192712 |
| Geneformer V1伪混合MLP | mean-last | 0.10220807 | 0.13665396 |
| Geneformer V1伪混合MLP | mean-penultimate | 0.11445558 | 0.10591986 |
| Geneformer V1伪混合MLP | native-inner-selected | 0.10967619 | 0.13949922 |
| Geneformer癌症104M伪混合MLP | cls-last | 0.08079015 | 0.09354760 |
| Geneformer癌症104M伪混合MLP | cls-penultimate | 0.07401466 | 0.06016873 |
| Geneformer癌症104M伪混合MLP | concatenated-native-views | 0.07421101 | 0.08242782 |
| Geneformer癌症104M伪混合MLP | mean-last | 0.07499217 | 0.07309713 |
| Geneformer癌症104M伪混合MLP | mean-penultimate | 0.07378096 | 0.08409153 |
| Geneformer癌症104M伪混合MLP | native-inner-selected | 0.07910187 | 0.07987149 |

Geneformer两版本的训练内选择伪混合读出均比各自的强冻结选择得到更低的Kang/Baron点误差；State的这一有限LoRA设置则没有一致收益。固定视图可能低于训练内选择，例如癌症104M的Baron `cls-penultimate`为0.06016873，低于其训练内选择的0.07987149；它保留在完整表中，不据查询误差替换选择规则。

当前M4主设置在这两组数据中的RMSE为0.03729300/0.02120984，均低于上述每个已测固定或选定适配读出。结合原技术任务结果，主方法在主表所列四任务与已测FM管线上点误差较低；这不证明所有模型家族、预训练目标、作者微调或更大预算下的普遍优势。EMixed在这些已测FM设置上也具有较低点误差，因此FM差距不能单独归因于新程序学习。相关贡献仍需同模型消融、强统计近邻和生物机制支持。

## 运行审计不等于统一效率比较

| 适配生产者 | 作业 | 原案例 | 控制器秒数 | 峰值CUDA allocated字节 |
|---|---:|---:|---:|---:|
| State100M LoRA | 3913 | 20/20 | 990.828154 | 2139087872 |
| State600M LoRA | 3914 | 20/20 | 2258.357764 | 7170470400 |
| Geneformer V1伪混合 | 3915 | 20/20 | 3425.920566 | 164389376 |
| Geneformer癌症104M伪混合 | 3916 | 20/20 | 4250.938385 | 929436160 |

这些适配复用了此前已完成的原生实测特征/捕获token；伪混合仍实际执行新合成的原生编码。表中历史控制器时间包含不同初始化与完整性开销，不能直接构造与M4或冻结模型的公平端到端速度倍数。统一冷/热、来源准备、适配、校准及查询成本按[效率协议](deconvolution-completion-evidence-v1.md)另行实测。

## 复现与采用

- [四个实际完整生产者固定清单](../../configs/deconvolution-biological-native-adapted-producers-v1.json)、[LoRA配置](../../configs/deconvolution-biological-lora-v1.json)、[伪混合配置](../../configs/deconvolution-biological-pseudo-v1.json)、[模块](../../src/emfm/models/biological_fm/README.md)与[入口](../../scripts/biological_fm/README.md)。
- State100M源 `678daf55b9e70c1c90be9729f1d74e1b6ade563b`；其余三生产者源 `ca7646ec44a8f7824246d9d57e7a8f3e1debea87`，LoRA科学文件与诊断一致。独立评分3960源 `55ecd54c449bdd1122a6640ada7ac50e6c613ca5`，不训练或重新选择模型。
- 本地 `results/native-task-records/20261209_biological_native_adapted/3960`；评分完成清单SHA `f22aa0245ea7c00a99bf4c085eb0f2261dd00ed6d4597eef9042181db7c73d52`，评分摘要SHA `87b2f55f65c30c97eef1ff14bdf79730bf4029687cde161f803c44ac83746147`，全部五份文件大小和SHA见`sftp-adoption.json`。
- 原冻结结果、两尺寸仅验证集GPU诊断、默认State采样失败及全部完整运行均保留，见[冻结报告](deconvolution-biological-native-frozen-results-v1.md)和[适配阶段记录](deconvolution-biological-adaptation-status-v1.md)。80个案例预测组仍来自原8/4位供体，不是80个独立生物样本。
