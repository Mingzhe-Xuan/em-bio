# GPGA 生物学应用的正文展示

当前稿件将两个真实队列组织为生物学应用验证。引言用血液免疫表型和胰岛
代谢关联引出可靠 RNA 来源推断的需求；结果小节按生物学问题、GPGA 输出、
独立测量和已知关联展开。正文应用部分展示预设的 GPGA 主终点。

胰岛应用在 77 名有 HbA1c 测量的供体中，恢复了 β 细胞 RNA 贡献与 HbA1c
的负关联：Spearman ρ = −0.464，p = 2.17×10⁻⁵，供体 bootstrap 95% 区间
为 [−0.632, −0.269]。调整年龄、BMI 和性别后，ρ = −0.404，p = 3.54×10⁻⁴。

血液应用在 156 名 RNA–流式配对供体中，以六折受试者留出读出连接 GPGA
RNA 贡献与八个原始流式字段。预测恢复 NK 增加、总 T 和 CD8 T 减少三个
预设年龄方向，三终点 BH q 分别为 0.00383、0.000153 和 0.00437。预测与
实测流式的相关系数分别为 0.459、0.567 和 0.240。读出仅使用训练供体的
流式标签，年龄不进入拟合。上述贡献均对应所选基因面板的 RNA 尺度。

主图采用紧凑的三联图：胰岛代谢关联、免疫衰老方向、流式测量一致性。
Nature 与 ICML 两种风格使用同一批固定数据。原方法比较、全部规模网格、
监督读出重拟合区间和参考设计敏感性保留在补充材料；原始研究记录与所有
预测不变。[原应用记录](downstream-applications-results-v1.md)和
[BLEND 扩展](downstream-blend-results-v1.md)继续提供完整结果。

## 稿件与源码

- [中文草稿](../paper/draft.md)：5.9 应用正文、B.11 完整记录索引。
- [ICLR 结果源码](../paper/iclr/sections/04-results.tex)：4.4 应用小节；
  [文末附录](../paper/iclr/sections/appendix.tex)保留完整扩展。
- [MDPI 正文](../paper/english/manuscript.tex)：3.6 应用小节；
  [独立补充文档](../paper/english/supporting-information.tex)提供完整分析。
- [可编辑配图代码](../../scripts/downstream_applications/application_layout.py)与
  [聚合展示输入](../paper/english/applications-evidence.json)。

直接编译方式仍见两版目录的 README。交付源码包包含对应的全部 LaTeX、
参考文献和 PDF/SVG 图形，不需要访问研究数据或服务器。

## 本地交付与核验

- [ICLR PDF](../../output/pdf/cspa-iclr/cspa-iclr2027.pdf)：正文 9 页，总计 31 页。
- [Nature 配图版正文](../../output/pdf/cspa/manuscript-nature.pdf)与
  [ICML 配图版正文](../../output/pdf/cspa/manuscript-icml-figures.pdf)：各 18 页。
- [独立补充材料](../../output/pdf/cspa/supporting-information.pdf)：13 页。
- [ICLR 独立源码包](../../output/pdf/cspa-iclr/cspa-iclr2027-source.zip)及
  [MDPI 独立源码包](../../output/pdf/cspa/cspa-manuscript-source.zip)。
- [新应用配图及两种风格的预览](../../output/pdf/gpga-downstream-applications/)。

配图由 4084、源码 `2ce0372b42a5a2214dd3bd67b51ab3a0d0c6c112` 生成。
两版编译由 4087/4088、源码 `95fdb261afdb15b900589bf2139ee2020c637dce` 完成。
4090 对全部 80 页稿件与 6 页配图预览进行了边界、缺字和引用检查；17 张
联系图及重点页面完成视觉检查。两篇正文和 ICLR 引用 55 条文献，独立补充
文档按实际引用核验 5 条。源码包全部成员与实际编译输入逐项校验。

旧版保留在各交付目录的 `revisions/before-application-presentation-20261211/`。
原来的两套应用比较图、四个组成 benchmark、模型和实验设置均保持。
