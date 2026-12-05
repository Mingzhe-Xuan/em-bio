# 经验记录

- sci-Plex2 harmonized 文件中的 `control` 不足以证明真实溶剂对照：公开处理代码曾把缺少条码身份的记录赋成 control，必须回查原注释。
- 分样后的条码／孔标签不自动等于独立培养重复；不能在缺失原始 sample 字段时直接把 6 个标签当作 6 次生物重复。
- 普通沙箱可能看不到真实用户的 SSH Host 配置；应先核对配置执行上下文，再诊断网络，避免把默认解析当作服务器故障。
- 当前工具沙箱允许普通源码写入，但 Git 元数据写操作可能需要升级权限；Git 初始化报权限错误时先重新检查真实仓库状态，不要删除或重建已由用户建立的 .git。
- 原作者的零剂量对照还要区分溶剂：Dex 为乙醇，其余为 DMSO，不能默认合并。原始条码表含 SAHA_100_E09 格式异常，恢复时明确排除而非自动修补。
- 发布检查必须扫描将推送分支的完整可达历史，而不只是当前暂存差异。初始化提交已经包含 138 MiB H5AD 时，新增 .gitignore 不能使其从历史消失。远端为空的情况下，可保留完整本地备份分支，创建不含生成物的干净根提交，再普通推送；不强推、不删除磁盘数据。
- Windows PowerShell 向 ssh.exe 传入包含 shell 引号的多行命令参数，可能使空字符串参数丢失。远端管理脚本应以字面量 here-string 经 stdin 发送给 bash -s，避免远端变量为空时变成不同命令；不要通过放宽门禁来修复传输错误。
- PowerShell 管道还可能在多行字符串末尾补 CRLF，令远端最后一个命令的参数带 CR。最终采用 Python subprocess 的 input=明确 UTF-8/LF 字节传输，保留引号并消除末行 CR；不要用多轮相同 SSH 命令盲试。
- 服务器系统 Python 可能没有 ensurepip；任务 venv 使用 --without-pip 创建后，可从经 PyPI 摘要验证的纯 Python pip wheel 引导安装，避免申请系统 apt 或污染其他项目。SOCKS 代理需要先在该 venv 安装 PySocks，随后再联网安装其他 wheels。
- PyPI 的 urls 列表没有兼容性排序保证，PySocks 1.7.1 的第一个 wheel 是 py27。引导安装必须按解释器兼容标签选择，不能取第一个 bdist_wheel；本任务仅选择明确的 py3-none-any 纯 Python 引导包，并加入回归测试。
- 本地已有名为 scripts 的第三方包，不能假定仓库脚本目录可通过同名 namespace package 导入。针对独立脚本的测试使用明确的仓库文件路径加载，避免依赖未安装的命名空间或误导入其他代码。此问题在环境准备连续失败检查中记录；不降低测试要求。
- 服务器在长 HTTP 传输中可能收到 TLS unexpected EOF。先确认具体进程已终止及代理健康；公开数据已有本地已核验副本时，可按授权使用 scp 传到独立临时文件并核对摘要，避免盲目重连代理或重复下载。作业提交必须在完整数据验收后进行。
- 工具编排不得在打印上一步结果后自动执行依赖动作；要先检查 exit_code。代理健康门禁失败后启动过一次 SCP，已停止该任务进程。之后所有门禁与依赖的传输／安装／提交分成独立检查步骤。
- 多次数据传输失败后应检查跳板自身的 SSH 配置，而不只看最终 Host：本环境 Guqq2 有保活、vlab 没有。可在不改用户配置的前提下为同一跳板添加命令行保活，并复用持久工作会话；是否稳定必须靠后续实际传输验证。
- 2026-12-03 FM 资源：同一公开文件成功下载若干范围也不能保证后续 CDN 域名持续解析；范围前缀和全摘要门禁允许有限重试／续传，不应因此重启健康 SSH 代理或修改系统 DNS。官方 PyTorch 索引也可能包含 pypi.nvidia.com 的依赖链接，uv 的远端 ZIP 失败不证明官方包损坏；可把 Torch 固定为官方带摘要的直接 wheel，其他依赖显式从 PyPI 获取。登录与计算 hostname 相同也不能忽略登录节点显式代理规则；直接资源验证放在 Slurm 内。
- 只读 ssh -G 证明目标 Host 的 ServerAliveInterval 不会自动补到 vlab；本机 vlab 实际为 0，Guqq2 为 30。可仅为本次工作连接通过 ProxyCommand 给原 vlab 加保活，而不修改用户配置或新建重复代理。OpenSSH [官方说明](https://man.openbsd.org/ssh_config#ProxyJump)支持该配置继承边界；它是否解决本任务断线仍须实际连接验证，不能当作已证明的故障根因。提交命令未收到 job ID 时，即使 SSH 已终止也须查精确作业名及本任务日志后才能重提。

- 2026-12-03：Windows PowerShell 的 here-string 经管道交给 Python 时，默认 OutputEncoding 可能把中文写成问号。此轮未发布的几段新增过程记录已重写校正；后续管道显式使用 UTF-8，优先 apply_patch，并在文档验收检查连续替换问号，不能仅因脚本 exit 0 判定文字保存正确。
- 2026-12-03：包镜像的单次完整测试成功不能保证后续每次 DNS 可用；先核实具体作业终态再做有界复测。大量依赖已装完但官方小型源码请求反复超时时，可以保留已装环境、只取消自身安装作业，确认终态后用 SFTP 传同摘要归档，再继续一致性验收；不得把下载等待计为推理性能。提交 CLI 参数必须先核对 --help，2833 参数错误属于操作失误，不是下载路径失败。

- 2026-12-03：原生 SE 类初始化时 pe_embedding=None，但发布 safetensors 含该冻结表。须按官方外部注入接口在严格加载前注册，并核对字典行次序／值；不能用 strict=False 或加载后覆盖来隐藏契约错误。实际 kernel 成功与完整模型加载成功是两项不同证据。
- 2026-12-03：Vlab 断开本地代理后，服务器仍可能保留回环监听。此次仅在本地无 SSH、句柄明确退出、用户 sshd 的唯一旧 PID／启动时间与任务代理窗口吻合后，按 AGENTS.md 精确结束该子进程并确认端口释放。不能把这一案例推广成结束所有 sshd 的理由；一次性管理连接以程序检查健康／pull／去重门禁，可减少长交互连接中断造成的提交状态不明。

- 2026-12-03：发布 Torch 元数据可能以 `numpy.str_` 为键，其 pickle 路径随 NumPy 1/2 改变，完整摘要正确也会被 weights-only 默认拒绝。显式检查静态全局列表并仅在局部上下文许可 scalar／dtype 与动态字符串 dtype 类；保留 weights-only，不以 `weights_only=False` 回避契约。静态列表不包含运行中构造的 dtype 类，需合成往返检查。参照官方 [PyTorch serialization](https://docs.pytorch.org/docs/2.7/notes/serialization.html)。

- 2026-12-03：较大的centered SW1或较少的基因零值不能推出神经预测方差收缩。2866实际trace为真实约两倍，方向相反；先测协方差再解释机制。标准训练限定方差校准及按校准验证指标选择预算，是宣称统计模型优于FM之前应完成的强基线；当前看到过的外层结果仍属探索开发，不能据此宣称预注册确认。

- 2026-12-03：长下载结束时再运行git rev-parse会把其间的正常pull版本误记为执行源码。wrapper固定开始版本并导出任务变量，新结果在开始时取值；旧格式记录保留，后续严格审计引用新重验记录，而不修改历史或放宽来源条件。网络诊断也必须保留具体错误：URLError不能说明原因，1KB可取也不能证明速度；2884实测直接curl取同一scverse范围成功，而代理显著更慢。

- Slurm 的已结束任务可能很快从控制器缓存清除，squeue -j 历史ID会非零退出。在 set -e 的管理脚本里这会中止后续独立操作。查当前队列用当前用户／精确作业名，终态优先核对本任务持久退出及完成文件；缺少历史队列项不能证明成功或失败。

- 20:17 +08:00：scverse已连续两次在成功多个范围后DNS失败；既有经验禁止修改系统DNS或重启健康代理。可显式传入当时公开DNS解析出的地址作为该下载进程的curl --resolve缓存，仍用原HTTPS主机验证证书，严格范围和发布摘要都不变；此选项必须记录来源、无默认固定IP，不等于镜像内容已验收。失败afterok会永久等待，应确认旧终态后更新自己等待审计的依赖，不能把等待当运行或重提交未知活跃写入。

- 2026-12-03T20:38+08:00：更新Slurm等待作业的Dependency只改变启动条件，不改变其已保存的命令参数。下载续传换了job ID时，必须同时核对审计命令里的完成记录路径；不能只改依赖后假定审计会引用新记录。错误记录路径应由严格门禁拒绝，修正提交参数并保留旧错误，不放宽来源校验。

- 2026-12-03T20:59+08:00：Paramiko 4.0 ProxyCommand.recv使用select读取子进程管道，在Windows报WinError10038；这是本地适配问题，不是服务器/数据错误。仅辅助工具可用有超时的队列读线程替代pipe-select，并以微型短读／EOF验证；关闭只处理该对象自己创建的Popen进程，不用宽泛os.kill。

- 2026-12-03T21:05+08:00：HTTP两次180秒均约2.3MB，不应再次提交4MiB块。块必须小于有效超时窗口可传数据量；本例改1MiB并给准备作业3小时，保持严格范围及全摘要。SFTP经原生／单连接均在大上传失败，继续重复并无新证据；保留并将任何append失败文件视为未验前缀，不能根据曾验证的512KB假设后来全部仍正确。下一有意义步骤是小块HTTP实际累计，不重启健康代理。

- 2026-12-03T22:58:15+08:00：原来源2894已保存77MiB完整范围，之后2894/2900连续TCP超时；公开DNS地址未变不能恢复网络，不再盲重试直连。已存在本地完整同SHA副本时可仅补剩余3.9MB到独立.partial；需全前缀比较、精确offset无buffer且逐请求确认，失败不能把排队字节当落盘。其可行性须实际SFTP证明，不预设为网络根因修复。

- 2026-12-04T01:49+08:00：R write.table/write.csv可省略行名占位表头，数据行会比header多一列。真实CellBench2935被旧reader拒绝；应以首行精确宽度区分两种已知格式，再逐行严格检查，不能丢掉第一个样本或放宽后续行宽。合成测试必须覆盖作者实际索引格式，而不只覆盖自建显式header。

- 2026-12-04T01:49+08:00：比例字段和不等于1不必然代表缺失。CellBench全部0.33等份标签合计0.99，原设计仍如此。保存源值并将名义等份/舍入精度作为显式评价假设；RNA质量、可测读数贡献和细胞数量比例须分别校准，不能直接沿用归一化计数的混合权重。普通Geneformer V2明确排除癌症细胞系，选择其默认316M并不免除领域适配和多家族强基线。

- 2026-12-04T02:10+08:00：GF资产3007 DNS失败、3008指定新鲜地址后TCP失败，不能再重提直连。Slurm代理探针3009的GitHub可达，HF返回302却因--max-filesize1024在重定向响应体处停止；这不证明最终权重域不可达，也不是完整文件。后续可用64KB有界范围容纳正常跳转体，仍须最终206/精确Content-Range/字节后才认为路线可用。管理末尾du缺路径导致exit1不撤销先前已收到的3009，作业状态必须独立核实。

- 2026-12-04T04:12+08:00：镜像索引root的HEAD403不代表包不可安装；Slurm3022实测同站/simple/transformers/GET直连200/0.378秒，代理同页同SHA。健康门禁应针对实际操作端点/方法，并把显式direct或proxy限制于进程环境。原生SFTP远端命令若需先pull，所有诊断必须走stderr，stdout只能为SFTP协议；失败不得继续启动服务。

- 2026-12-04T09:47:04+08:00 Windows资源父helper可能在已communicate等待子结束后因GBK输出U+FFFD而抛错，不能将父输出失败误判为远端文件损坏或盲重启代理。父/child显式PYTHONIOENCODING=utf-8与stdout errors=backslashreplace，并保存失败输出再恢复同SHA断点。修改下一子进程脚本必须用临时文件原子replace，避免活跃父循环启动时读取半写代码。
- 2026-12-04T12:53:42.000+08:00 PowerShell默认不因外部python非零退出而终止后续命令，最后git diff --check成功会掩盖前面SyntaxError。文档追加优先使用UTF8 apply_patch；外部命令必须逐项检查退出码再执行依赖的commit/push，不能用整段shell最后exit_code推断每条命令成功。本次未导致错误代码发布，但验收记录需补记。
- 2026-12-04T13:24:00+08:00 数值型作者DWLS原实现含1e-6预测floor和绝对迭代tol，签名与query应显式使用相同CPM尺度，不能无说明把单位和为1的概率传入再声称复现。本项目将未改作者四函数隔离在models/author_dwls，资源完整性在执行前验证；原R包与作者Python实现分别标注。任务控制器的科学有效性（训练角色、校准及query隔离）独立于作者函数数学测试检查。
- 2026-12-04T14:13:03.000+08:00 Geneformer V1发布含bert.embeddings.position_ids，新版Transformers默认将此buffer排除state_dict；必须核对与原架构arange值/shape/dtype完全一致后保留为persistent，而非丢弃所有unexpected keys。Safetensors共享decoder别名缺失只能由模型对象真实共享storage证明，不能按名字猜测/随机初始化补独立权重。固定原生BERT及作者extractor须经GPU原生loader重放，tiny本地兼容测试不等于服务器已验。
- 2026-12-04T14:13:03.000+08:00 Windows打开的HF Arrow数据通常被memory-map，不能原地写坏作为负测试；可损坏同一manifest中的未映射轴文件，验证在任何Arrow解析前拒绝。科研Arrow输出保持只读。SFTP窗口ACK可能远慢于登录/metadata，阶段时间必须分开记录，不能把大传输慢误归因于1080未绑定或重复重启健康代理。
- 2026-12-04T14:24:47.000+08:00 Paramiko4.0 ProxyCommand.send在bufsize0原始pipe上忽略write返回值而返回len(content)；socket适配层应上报实际写入量，Transport才可正确续写。这是可由fake short-write复现的契约缺陷，是否影响本次Vlab需真实short-write计数，不可凭代码缺陷便归因所有TLS/大文件超时。新适配器放独立infrastructure模块，不能散落到生物算法业务代码。
- 2026-12-04T14:45:14.000+08:00 Bash EXIT trap里的$?在未显式处理信号时可能为0，不能据其把被终止作业记为成功；旧wrapper真实TERM控制复现durable0（Windows native返回3840），新CPU/FM/GF wrapper显式HUP129/INT130/TERM143再触发EXIT。SIGKILL无法写trap，缺状态/缺completed仍必须视为未验。Slurm可能在提交时复制wrapper，当前旧作业不会自动获得修复；完整产物门禁不能取消。
- 2026-12-04T16:21:00+08:00：官方资源1KiB206及前缀摘要成功不足以证明bulk传输可行；本轮原SOCKS完整V1请求240秒仅266417B，holder随后明确Vlab断开。302时max-filesize也可能先拒绝重定向响应体，既有02:10经验已记，应该先查经验再设阈值。新探针需保留范围、资源上限、最终状态与摘要；不同执行上下文Windows registry getproxies可为空，不应因KeyError冒称远端网络故障。单普通连接v38小结果成功而同串行native bulk失败，不足以证明并发是根因。配方预算中三个同recipe库共享名义标签，必须分开库数和不同标注配方数，不把技术重复当独立标注/生物重复。
- 2026-12-04T17:32:30+08:00：EMixed完整544KB源码ZIP包含大量重复文档图片，RNA核心仅6483B且只依赖base R。完整ZIP SFTP在健康200/pull成功、专用holder仍存活时ACK超时，说明不能把一切归因代理已丢失。未来可由完整已验原ZIP构造只含未经修改核心的tiny传输包，必须保留原publisher来源/完整原core SHA及唯一成员/完整transport SHA门禁，先加故障测试再支持，不直接放宽现有完整性检查。原生5项R测试已经证明与多项式计数MLE同模型，代码cell_size未使用只限该固定公开版，不可据此声称原论文未校正或提出新算法。
- 2026-12-04T18:01+08:00：R资源下载连续3失败后查阅本文件Range/代理经验。官方26MB流两次IncompleteRead但确认206续传，USTC实际URL403；不覆盖已落盘13MiB。改为每请求2MiB且严格验证Content-Range/长度，仅完整publisher SHA才采用；这是HTTP资源字节策略，不重启SSH代理或更换科研输入。

- 2026-12-04T18:06+08:00 Ubuntu .deb的data.tar可以是zstd，Python3.12 tarfile默认不支持；仅资源元数据检查可用已有zstandard流读取，不能先getmembers后再extractfile回读同一流。R Debian包依赖post-install创建/etc/R/Renviron，私有解包必须从Renviron.ucf生成并修复其绝对etc链接；仅改R_HOME不足以重定位原shell launcher，需单独task RHOME启动器和原launcher私有路径调整，Slurm实际R才是验收。

- 2026-12-04T10:12Z 任务.venv可能链接系统Python3.10且该系统未安装ensurepip；已存在venv不代表能用默认-m venv再建含pip的新环境。只托管非Python运行时时可明确--without-pip，遵守先创建venv且不需要系统apt。sacct accounting在本集群disabled，应scontrol+durable exit+completed联合验证，管理查询不能因sacct失败提前跳过实际记录。

- 2026-12-04T14:40Z Zenodo计算节点direct首范围超时，实际job代理路径可通过健康并完整取得3MiB，但随后Vlab断开/TLS EOF；这证明短范围不是整段bulk稳定性，不能盲重启同路线。hf-mirror新域direct首权重TCP也超时，config完整不代表模型完成。HDF5内部已压缩，整资源ZIP仅41.50->41.16MB，先测传输收益再新增封装实现。临床deconvData提供处理后counts/flow，优先找已公开派生资源避免全FASTQ；同时counts/TPM相同发布MD5是需审计的输入单位问题，不能单凭文件名认证。

- 2026-12-04T15:21Z 本轮SFTP旧589824B计数前缀先全SHA对照本地同前缀后续传，临时窗口close/ACK/stat及全文件SHA才发布。SSH内compress=True实际协商zlib@openssh.com；一次EOF后已确认1310720B参考前缀，下一连接同样验证后完成剩余参考和8.38MB Morandini。只能据此确认本次传输成功，不能据此认定已定位链路根因或长期bulk稳定；保留大权重同SHA/ACK/不可覆盖门禁。原meta含Subject、GSM_rna、SRR_rna及多个父子flow字段，分母不同，供体ID配对和比例校正是两项独立验证。
- 2026-12-04T15:25Z：Paramiko同一SSH连接的各exec channel不共享cd；首次健康/pull channel的cwd不能传递给后续channel。后续若使用相对任务路径必须再次显式cd（仍沿用同连接已完成的source门禁），否则相对logs FileNotFound不能解释成作业记录丢失。
- 2026-12-04T15:33Z：为只写数MiB的原资源审计使用/dev/shm时，仍须在实际Slurm作业内检查空间、仅任务UID/repo私有目录和明确volatile输出；/dev/shm是节点本地，提交必须限定到可经已授权Guqq2取回的相同compute节点并记录NodeList。原盘不足不能靠移除8GiB保护或删除他人数据解决；全部输出SFTP完整SHA采用后才清理精确run，未取回不算科研结果。

- 2026-12-04T15:48Z Three patch-context failures in this unit came from reconstructing nearby Chinese text instead of copying the current exact file content (including the final noun). Re-read exact UTF-8 lines, use smaller patches and verify landed state; a multi-file patch failure leaves all files unchanged. PowerShell Unicode pipe issue was caught and corrected before publishing; use apply_patch or ASCII-only helpers, following the existing encoding lesson.

- 2026-12-04T16:08Z Three consecutive large V1 resource attempts in this phase failed (Paramiko ACK timeout, resumed SSH EOF, native OpenSSH SFTP target not responding). Reviewed existing Vlab/SFTP lessons: successful small metadata and end-to-end HTTP do not establish long bulk stability, and a live listener is insufficient. Actual second prefix had advanced from5963776B to13369344B and was fully verified, so lack of periodic progress print was caused by non-MiB-aligned modulo logging, not zero acknowledged progress. Native SFTP did not report completion. Stop same-route bulk retries, retain exact temporary bytes and publisher SHA gates, diagnose SSH/Vlab and local public network without restarting a healthy holder.

- 2026-12-04T16:16Z Windows PowerShell does not expand path patterns for rg like a POSIX shell. Use rg --glob with a real directory (for example rg --glob test_cellbench*.py PATTERN tests), and discover exact filenames with rg --files before Get-Content; repeated wildcard-path errors are local search syntax issues, not missing project data.

- 2026-12-04T16:55Z Capping each native SFTP continuation to at most2MiB of new canonical prefix bytes allowed7 complete sessions plus one interrupted131072B session to finish41.18MBV1; every next prefix was fully hashed against original local bytes. This is actual route evidence, not a proven Vlab root cause or guarantee for larger models. Full Slurm publisher SHA and native oracle were still mandatory. Opaque ZIP_STORED packaging and2MiB SFTP download sessions retrieved7.88MB/116 artifacts with all SHA checks. V1 small encoding timers exclude Python imports and are not directly comparable to EM cold entry; domain-mismatched pretrained controls cannot substitute for appropriate cancer-domain models.

- 2026-12-04T17:35Z Cancer first-part loop repeatedly failed stat remote: No such file because native OpenSSH reput requires an existing target. This was a local command-selection error, not a failed proxy. Reviewed existing lessons (no equivalent entry), stopped exact uploader38568/child tree after PID-parent-creation checks and preserved outer collector output. First zero-prefix upload must use put into the temporary filename; only nonzero verified prefix uses reput. Add a two-no-advance stop and immediate stop for deterministic path/permission errors; bounded repetition alone does not make blind retries useful. Sole holder74453 was not restarted.

- 2026-12-04T18:04:45.698183+00:00 Shared persistent filesystem free space can drop between a successful source-only audit and later job submission even when this task writes little; actual8.893GB fell to8.556GB. Preserve original8GiB guard rather than deleting unknown results or lowering it. Use explicitly owned node-local RAM outputs only with recorded Slurm node/path, real output-filesystem scratch checks and full SFTP artifact adoption before cleanup. Bulk result verification/packaging belongs in Slurm, even if bytes are only copied/hashed. Local Windows CRLF asset-manifest SHA can differ from canonical Git/server LF; compare the published blob when checking server provenance, never relax the exact runtime manifest check.

- 2026-12-04T18:57:08.585481+00:00 Evidence download with bounded2MiB prefetch/max4 requests completed84.9MB/1985 artifacts after retaining47.19MB across one bannerEOF; successful end-to-end200 diagnosis reused the original holder. It improved practical throughput here but does not establish the Vlab failure cause or unlimited bulk stability. Preserve immutable fullZIP/member SHA gates and one ordinary connection; management-only helper stop/yield markers prevent overlap without repeatedly killing active sessions. Git partial clone --filter=blob:none --no-checkout plus explicit R-source blob reads audited a large data repository without downloading matrices; do not use size queries that lazily fetch every data blob.

- 2026-12-05T00:45:29.747421+00:00 All task /dev/shm roots actually disappeared across a six-hour tool/goal gap on the same node42; previous file counts were historical, not durable resource adoption. Keep resource transfers in persistent task cache when progress spans turns. The generic8GiB reservation was an earlier multi-resource planning estimate, not a user AGENTS rule; for a fixed417MB model with no environment/dataset changes, use a published exact-byte recovery bound including duplicate parts/model and output scratch, retaining an explicit4GiB reserve. Do not bypass publisher hashes, lower unrelated experiment guards or delete unknown files to recover space.

- 2026-12-05T01:17:22.563022+00:00 Slurm sbatch --wrap is interpreted by /bin/sh, even if the submitting connection runs bash. A wrapped set -euo pipefail fails immediately on dash and says nothing about actual HTTP/network availability. Use an explicit bash --noprofile --norc -c argument, quote via shlex.join and locally validate the embedded management Python/shell before submitting. No resource bytes were overwritten by failed probe3251. Also validate collected terminal test results before writing acceptance wording; preserve/correct failed outcomes rather than asserting tests passed in advance.

- 2026-12-05T01:31:21.406291+00:00 A live compute HTTP recovery job depends on the particular local reverse-forward holder. Observed Vlab remote close of47562 coincided with curl56 after110 canonical parts; sibling requests were stopped by the fixed-wave failure gate. No native afterok job ran. Confirm the old process/port is gone and end-to-end200 on one replacement before resuming; cancel only exact receipt-owned PENDING dependency children, retain their failure record and all checked resource bytes. Successful small probes cannot certify long transfer stability.

- 2026-12-05T01:39:04.333679+00:00 A second new holder81519 also closed remotely during four-way HTTP while local GitHub and HuggingFace HEAD both returned200; immutable SFTP failed before its data phase. Temporal correlation does not prove concurrency is the cause. Stop same4-way bulk; isolate SFTP and test one bounded256KiB/s request at a time, retaining fixed SHA and explicit40s/no-retry stop. Fresh proxy health alone does not establish sustained Vlab transfer stability.

- 2026-12-05T01:48:38.408256+00:00 Do not use /dev/shm for any scientific output that must survive job/connection boundaries: on node42 all task RAM roots vanished within~20minutes, including successful3249/3250 source artifacts and3252 archive, despite small metadata having been SFTP-verified earlier. No code in the current helpers deletes these roots; the external cleanup mechanism is unproven. Treat missing artifacts as lost evidence, not a network retry. Rerun unchanged short experiments into explicitly budgeted persistent paths; preserve historical previews but do not publish them as fully adopted science.

- 2026-12-05T02:13:58.862710+00:00 Do not couple valid resource evidence to a particular acquisition transport. Failed public-HTTP jobs are historical failures; a later SFTP-supplied model is still independently certified by all200 canonical part hashes and full publisher model SHA plus native loader replay. The cancer packager therefore requires seven successful assembly/native jobs, or eight if HTTP is explicitly declared(success then mandatory). This changes no model/accuracy integrity criterion. Reducing repeated new health/SSH sessions allowed one64MiB SFTP segment, while a transientGitHub403 resolved to200 on root/repository/actualgit endpoint without restarting the healthy holder.

- 2026-12-05T03:48:14.554533+00:00 Three persistent Paramiko SFTP writer sessions52091/64510/17860 advanced complete canonical parts but eventually droppedEOF (165formal current). Reducing maxparts and changing512KiB to2MiB closed writes did not establish stability; no causal duration/byte-cap diagnosis. Reviewed existing native2MiB-prefix, EOF/ACK and healthy-holder lessons; stop this persistent writer route and return to one bounded native OpenSSH SFTP put/reput per exact2MiB part with independent prefix/full SHA gate. Keep sole57347 when end-to-end health succeeds. Native evidence source365MB includes229MB repeatedJSON; lossless ZIP_DEFLATED is useful here unlike already-compressed HDF/weights, and must preserve all original member hashes and conservative uncompressed scratch reservation.

- 2026-12-05T05:55:20.989431+00:00 Assay information budget: do notcount storedratio fields asindependent labels. Kclasssimplex hasK-1 degrees; parenttotal pluschildren canreconstruct every leaf despitefewercolumns. Inpartialgatev1, fivehierarchicalratios reconstructall6classes exactly, while truecoarsepanels performpoorly. Preservefrozenprotocol andnegativeoutcomes; annotate equivalenceafter observation, never relabel completeinformation asweak supervision. Acrosssample shared-yield identifiability isseparatefrom per-sample labeldimension and noisyfullrank isnot populationproof.

- 2026-12-05T06:12:53.694765+00:00 Formal model transportparts are resource duplicates afterfullpublisherSHA adoption andindependentcomplete localbackup, unlike scientificpredictions/checkpoints. Pruneonlyexplicitcanonicalpart filenames afterentiremanifest/part/model validation anddurableper-directorypreflight; keepmanifests, partialprefixes andformalmodel. A laterdirectory failure cannot roll back earlierdeletions, so retainallpreflights anddo notblindlyrerun a complete-cacheplan afterpartialsuccess. A singleincoming/formalinode enablesoriginal316 recoverywithout anotherfullcopy; prefixsizealone neverjustifiesbudgetsubtraction.

- 2026-12-05T06:35:16.982292+00:00 Original316 nativewholefile SFTP11327 advanced16121856->34504704->35258368B, with3354-3357 independentlysuccessfulfullprefixSHA andall5recordSFTPadoption each. Four255nativeexits (lasttwo showednoverifiedadvance) followedby ordinaryParamikobannerEOF; stopcontroller ratherthanretryunchanged. Healthy200/pull observed beforepriorwrites doesnotguarantee nextVlabchannel. Keep verifiedprefix/formalconfig andsameholder untilactualdiagnosis, nevertreatnetworkfailure asmodelresult. Followearlier nativepart/EOF lessons; next oneboundeddiagnostic andavailable104adaptation, not blindproxyrestarts.

- 2026-12-05T07:46:58.984719+00:00 The sandbox account can have a different ssh -G configuration (observed codexsandboxoffline/hostname guqq2 instead of the authorized user host). An assertion failure before connecting is not Vlab/proxy/model failure. Use the authorized escalated bounded helper with the actual configured identity; keep strict known-host checks and the existing healthy proxy. Never remove hostname/user assertions to force a connection. Two local multi-file patches also failed on guessed unrelated headings; keep exact independently verified patch contexts or append UTF-8 logs, not guessed context.

- 2026-12-05T08:09:14.529516+00:00 An intentionally lean CPU environment supported prior count experiments without pandas; a new data-preparation module import can still add an undeclared dependency before any biological work starts.3368 failed at import. Using stdlibcsv+NumPy preserved literal NA/001 IDs and integer/scientific-notation counts, avoided environment mutation, and native3370 subsequently completed with exact source/roles/count replay. Local default environments are not proof of the actual Slurm dependency surface. Keep temporary R export/call scratch on the explicitly reserved persistent filesystem.

- 2026-12-05T08:34:49.449288+00:00 Slurm ordinary users may submit a longer initial time limit but cannot increase a running job time limit on this cluster: exact3381 scontrolupdate to1h returned Access/permissiondenied while20:12RUNNING. Do not retrywithsudo or touchotherjobs. Source-matched originalrun/exit and exactupdateproof stayretained; iftimeoutexpires submita distinct adequate-walltime run withunchangedscientificparameters andproperdependency/sourcebinding. Metadata provedR100percentCPU, so emptycapturedstdout was not proxyfailure or a hungjob.

- 2026-12-05T09:17:05.819203+00:00 Freshholder23190 passedsourcehealth/pull andsubmitted3403-3411, thenCB104MB4MiBwindow/16prefetchtransfer failedEOF after2555904B whileholderreset; previous31819failedduringGitpull. Reviewedsmall-session/max4prefetch andVlab/HTTP lessons; do notrepeatunchangedlarge routeorassumelistener/HTTP200provesbulkstable. Preserveallbytes/fullarchiveSHA gates. Distinguishscientificvalidation(allsource hashes+independentnumericalreplay+fullpredictions) fromlocalbackup oflargeweights; anynewcompactaudited-results artifact must beprospectivelyscoped, fullyverified, andclearlydiscloseretainedcheckpoints ratherthanpretendoriginaldeploymentbundlefullycopied.
