# 扩展到另一个 screen：前置审计

状态：已完成官方文件身份和版本核对；首次完整下载因网络超时退出，尚无
完整矩阵或外部预测结果。已找到可用传输候选，仍须完整发布MD5验收。
选择另一个screen及不同cell line是检验当前单药物案例泛化的需要，不按是否
有利于EM挑选药物或删去失败。SciPlex3与当前pilot来自同一原始研究，不可
包装成不同实验室的完全独立复制。

[Pertpy1.0.1源码](https://pertpy.scverse.org/en/1.0.1/_modules/pertpy/data/_datasets.html)
将其描述为A549／K562／MCF7三种细胞、188化合物screen。该说明不能代替
具体文件的细胞数／QC／剂量／重复审计；名为`sciplex3_raw`的另一个整理版
还有不同预处理历史，[官方仓库issue](https://github.com/scverse/pertpy/issues/1031)
已指出歧义，不能混为同一raw文件。

2026-12-03实际取得两个官方Zenodo记录的JSON，发现同名文件内容不同：

| 固定record | 字节 | 发布MD5 | 用途 |
| --- | ---: | --- | --- |
| 10044268 | 2456030368 | d1f51b9f8de35ca07638132539da9a99 | 记录旧版，不采用 |
| 13350497 | 2526631614 | c9e70629505d98c7ca1a837f62b14e89 | Pertpy现行指向，候选采用 |

来源为[10044268 API](https://zenodo.org/api/records/10044268)与
[13350497 API](https://zenodo.org/api/records/13350497)。固定链接和发布摘要
进入`configs/external-validation-data.json`；尚无本地或服务器完整内容验收。
完整下载后另记录SHA256，不将派生值叫发布者签名。

网络结果不是数据可用性结论：2877首次8MiB范围下载于11:06:56 UTC exit1。
2883的1KB探测对scverse得到URLError，不能据错误类型断言文件不可用。
2884进一步在计算节点做直连／代理的有界1MiB对照，scverse直连成功206，
总长2526631614、1MiB耗时3.147秒（约333KB/s），前缀SHA256为
`6581870839bbf8cf6092fb3e3e1af8246fe25bf0848dad8ad4b155e84464202a`。
计算节点的代理路径已独立验证可达，但该数据路线45秒仅收到70226字节；
两个publisher路线当时403。因此选择显式scverse直连作为传输候选，完整
发布MD5保持不变，不能以长度／前缀校验替代最终完整性或生物身份审计。

2885随后用该直连取得704643072字节完整范围前缀，于11:48:00 UTC因DNS
失败exit1；前缀保留，尚无完整文件。新的分块H5AD审计入口已通过6项
微型HDF检查和87项CPU回归，涵盖CSR／CSC、稀疏结构、空行、非有限／
非整数值及缺失标签。真实审计仍须等待完整MD5／独立退出通过；非负整数
形式不自动证明原始计数出处、生物重复或剂量单位。

下一步只通过Slurm取得完整文件，先检查X是否原始计数、基因与条码身份、
药物／单位／车辆、样本／重复关系、条件覆盖和QC；再冻结外部拆分、最低
细胞数与训练预算，之后才进行模型比较。优先审查当前四种机制药物是否有
明确身份匹配，保留所有可用cell line与符合预先规则的条件，不按结果筛选。
原生模型预训练是否覆盖这个screen也需审查，不能预设无重叠。

当前主要结论已经受一次反驳：训练限定的简单方差校准将State的分布误差
大幅降低。外部试验必须包含这种强对照、经验插值及同族直接优化，并区分
均值、异质性、测量噪声和完整成本。新的数据本身不是论文创新。

2026-12-03来源补查发现新的身份门禁：原作者固定commit的
[Notebook3](https://github.com/cole-trapnell-lab/sci-plex/blob/079639c50811dd43a206a779ab2f0199a147c98f/large_screen/Notebook3_preprocess_data.R)
要求两轴hash UMIs和top/second比例各至少5、两标签非缺失、rt_well不为1，
并将24h另取。当前公开[scPerturb转换源码](https://github.com/sanderlab/scPerturb/blob/c98c9c47787122ae7cefdc5c4cf4a616bfd8da31/dataset_processing/snakemake/subworkflows/SrivatsanTrapnell2020/SrivatsanTrapnell2020.py)
明确删除这些hash字段、车辆及若干原始身份列。该源码版本不是已证明的
Zenodo构建commit，须用实际H5AD列核对，不能据源码直接宣布本文件缺列。
[GEO GSM4150378](https://www.ncbi.nlm.nih.gov/geo/query/acc.cgi?acc=GSM4150378)
SOFT已下载6788字节，列出原始pData.txt.gz；可候选精确按cell ID连接恢复。
未完成原始注释连接前，不能把全部标签视为高置信真值或声称复现作者QC。
原作者hash映射、药物表、两notebook已缓存固定commit，观察SHA保留；
尚未下载pData或执行真实连接，不把此步骤当作完成身份审计。

2886从704643072续至796917760字节后于12:12:42 UTC再次DNS exit1；
2887为DependencyNeverSatisfied，尚未运行。新的任务限定公开地址缓存
仍要求原域名证书及完整摘要，用以处理此网络故障，与模型表现无关。

原始pData参考实际从GEO HTTPS取得84673357字节，完整观察SHA256
860ba5c21846e2cfe97c39c805895982ef9db4b108cdf8b841a4a91be65024c2，
不是独立发布校验和。头两行显示R表格有隐式行名，行名与cell列均须核对；
不能用普通CSV默认列数直接读取。六资产清单固定于configs/sciplex3-source-assets.json，
后续服务器独立取得并核对相同参考字节，身份连接／gzip CRC仍待调度。

原始[论文正文与图3](https://pmc.ncbi.nlm.nih.gov/articles/PMC7289078/)
独立确认大screen浓度为10／100 nM与1／10 μM；结合作者dose key，可将
SciPlex3的10／100／1000／10000数值映射为nM。论文描述每条件两重复，
当前文件的标签与实验单位仍须原始hash映射连接，不将细胞或plate数当独立
重复。此证据不解除SciPlex2的单位／技术拆分不确定性。

2888已实际推进至2449473536字节，未见curl错误；未完整前仍不采用。
原始来源2889在首个GitHub小文件连接超时exit1，尚未尝试pData。
已有本地完整核验的5个小来源文件，可依授权用SFTP临时名／全SHA校验
补入服务器数据目录，再让同一下载入口验证它们并独立下载GEO pData。
不修改服务器tracked源码，不将下载错误视为生物数据失败。

实际矩阵验收（2026-12-03T20:55+08:00）：2888完整下载、2891独立重新MD5／SHA与
分块存储扫描均exit0。2526631614字节、发布MD5 c9e70629505d98c7ca1a837f62b14e89；
派生SHA256 603ed16c5e25401c8a7f5bb0b2b045179701017d65dcfc6aeea71722a66cd10a。
799317细胞×110983列，1007419688个规范CSR项，无非有限／负／小数／显式零。
36522细胞缺整理身份，不能当对照；独特基因符号110983、Ensembl 110938，
不自动合并重复。原作者另有ENSG人类基因过滤，后续须实际审查前缀；
organism字段统一human不替代该基因审计。数值计数形式不证明完整原始来源。
原始pData服务器取得仍未完成：2890首4MiB三次180秒失败，已有5个小来源
SFTP全SHA采用；原始注释通过独立临时名SFTP完成后才做严格cell-ID连接。

实际基因来源与读取集成（2026-12-03T21:52+08:00）：2896以1CPU／2GiB退出0，
耗时2.515秒（含完整SHA核对）。110983列中，ENSG为58347，ENSMUSG
为52636；Ensembl唯一110938，重复不自动聚合。五个固定行的有界读取
与独立原始HDF展开逐值一致，显式人类列读取也一致，抽样库大小与ncounts
一致。这五行不是全人群UMI覆盖率估计；不能据少量样本断言小鼠计数均
可忽略。后续表达预处理明确筛选ENSG列，再审查模型词表覆盖。
完成／退出两JSON已同连接SFTP全SHA取回到v6，累计150份小记录。
原始pData最新确认29360128字节完整范围（2894），尚未完整，2895等待；
此阶段没有外部模型训练、准确性结果或EM替代结论。
