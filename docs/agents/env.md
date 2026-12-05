# 环境记录

2026-12-03：CPU／FM Slurm wrapper新增任务专属`EMFM_JOB_SOURCE_COMMIT`，取自wrapper开始时固定的`task_source_commit`并导出给Python。下载／审计新记录优先使用该值，避免长作业期间正常Git pull使完成时HEAD冒充执行版本；无包版本／虚拟环境变化。已有旧wrapper作业不被追改，仍保留原记录；必要时在新格式作业重新完整验收文件后再接严格审计。

## 本地检查

2026-12-03：Windows PowerShell；现有 Python 为 `F:\Anaconda\python.exe`，Python 3.12.7，PyTorch 2.11.0+cpu。NumPy、SciPy、pandas、scikit-learn、h5py、requests 可用；anndata、scanpy 不可用。现有 pandas 导入报告 numexpr／bottleneck 可选依赖版本警告。避免直接修改这一共享环境；后续实验优先隔离环境。

用户可提供最多一张 32GB RTX 5090；尚未在目标机器确认设备、驱动、CUDA 或显存占用。

## 服务器环境

已确认系统 Python 3.10.12。统计核心所用 Python 特性支持 3.10，因此把包的最低版本说明调整为 3.10；若未来某个 FM 要求更高版本，为它另设环境，不降低该模型要求。

预先记录的创建方案：`python3 -m venv /home/xmz/projects/em-bio/.venv`，仅作用于本任务。先在该环境中离线安装经 PyPI 公布摘要核对的 PySocks 1.7.1 wheel，再通过显式回环 SOCKS 代理安装 `configs/requirements-cpu.txt` 的二进制 wheels；不从源码编译。固定版本为 NumPy 1.26.4、SciPy 1.15.3、h5py 3.13.0、scikit-learn 1.6.1，另安装本地项目的 editable 包。安装后 freeze 到忽略目录，记录实际版本。当前不安装 GPU/Torch，不复用或修改其他项目环境。

配置／安装属于轻量操作，训练、预处理、评测和明显编译负载必须通过 Slurm。服务器约 49 GiB 可用磁盘，compute 节点 48 CPU，其中检查时 16 个空闲；未修改其他任务。

首次创建发现系统缺少 ensurepip。修正方案使用 `python3 -m venv --without-pip .venv`，从 PyPI 下载并验证 pip 25.1.1 与 PySocks 1.7.1 的纯 Python wheels，再以 wheel 的 zipimport 路径执行 pip，离线安装 pip/PySocks 到本任务环境。随后按原方案安装固定二进制依赖。该方案不使用 sudo、apt，也不修改系统 Python；实现记录在 scripts/bootstrap_cpu_env.sh。

实际安装已成功：Python 3.10.12、NumPy 1.26.4、SciPy 1.15.3、h5py 3.13.0、scikit-learn 1.6.1，及 pip 25.1.1、PySocks 1.7.1、setuptools 75.8.2、wheel 0.45.1。完整 freeze 在服务器本任务 logs/environment-cpu-freeze.txt。任务代码以 editable 形式安装。后续更新将 pip 缓存固定在任务 cache/pip，并在离线 Slurm 入口清除登录节点回环代理变量，避免假定计算节点可访问该代理。

硬件实测：Slurm GPU 探测 2778 报告 NVIDIA GeForce RTX 5090、32607 MiB 显存、驱动 580.178.04。尚未安装／验证支持该 GPU 的 Torch CUDA 环境；硬件可用不代表 foundation-model 基线已跑通。

## 待本地开发例外的环境准备

本地完整数据和源文件已存在；只准备依赖与 CLI，不在获准前运行真实数据训练。计划以已有 F:\Anaconda\python.exe（3.12）创建任务专用 `.venv-local-cpu`，uv 缓存位于本项目 cache/uv-local；安装与服务器相同的 configs/requirements-cpu.txt 固定科学计算版本及本项目 editable 包，不改动共享 Anaconda。获准后的开发命令最多使用 2 个 BLAS/OMP 线程，明确标为 local-development，正式 GPU 比较仍走 Slurm。

实际准备完成：`.venv-local-cpu` 的 Python 3.12.7 与 NumPy 1.26.4、SciPy 1.15.3、h5py 3.13.0、scikit-learn 1.6.1 已核对，21 项测试通过；没有进行真实数据训练。uv 管理的该环境无需安装 pip，使用 importlib.metadata 核对包版本。

## 预训练模型环境准备（尚未创建）

固定源码的 State 0.11.3 要求 Python >=3.11,<3.13 和 NumPy >=2.2.6，不能直接安装进当前 Python 3.10／NumPy 1.26.4 统计环境。先检查系统可用 Python 3.11／3.12 与实际剩余磁盘，再用合适的 python -m venv 在本任务目录创建隔离 FM 环境并记录，然后安装依赖。若缺少解释器，需在任务缓存准备可校验的独立解释器，避免改系统 Python。

GPU 依赖优先核查 PyTorch 2.7 的 CUDA 12.8 官方二进制；官方说明该组合支持 Blackwell。具体 patch 版本和 wheel 必须先核对，不能把版本文档当作 RTX 5090 kernel 实测。State 依赖与统计拟合分离，模型输出以数值文件交给固定统计环境；本轮先验证各资源路径，尚未下载权重或创建 CUDA 环境。

实际检查（本轮）：系统仅 Python 3.10.12，未找到 3.11／3.12／uv；磁盘剩余 48G。Slurm 2814 明确验证 curl 直连 PyPI 与官方 PyTorch 索引均为 HTTP 200，HF 域名 DNS 解析失败；同节点回环 TCP 1080 可连接，但对上述资源的 SOCKS 请求超时，不能用于安装可用性的结论。

下一环境创建方案：在 Slurm 中用 curl 从 PyPI 官方固定 URL 获取 uv 0.13.12 Linux wheel（17871043 字节，SHA-256 b474962e22ab0a1ee00921698763df427e944c166e27b0699c7f87db4dc80f7a），校验后只提取任务缓存内的 ELF 工具；使用其管理的 Python 3.12 放入 cache/python，禁用全局 bin 链接和 PATH 修改。先验证 Python 构建来源网络，再运行该解释器的 python -m venv .venv-fm；创建成功后记录具体解释器／pip 版本，再另行安装模型依赖。CPU .venv 不变，不使用 sudo 或修改系统 Python。

实际创建已核实（Slurm 2817，源码 d7d39ae，03:37:45–03:40:35 UTC，exit_code=0）：uv wheel 的完整发布摘要通过；uv 0.13.12 获取 CPython 3.12.16 到 /home/xmz/projects/em-bio/cache/python/cpython-3.12.16-linux-x86_64-gnu，并用该解释器的 python -m venv 创建 /home/xmz/projects/em-bio/.venv-fm。实际 Python 3.12.16、pip 26.3；logs/fm-python-bootstrap-2817.json 明确 model_dependencies_installed=false，尚未安装模型依赖。磁盘剩余约 47G。原 CPU 环境不变。

下一安装计划：只在已创建的 .venv-fm 内，经固定 uv 工具安装 torch==2.7.1+cu128，第一阶段索引为官方 https://download.pytorch.org/whl/cu128；随后从 PyPI 安装 configs/requirements-state-embedding.txt 的固定最小 SE 推理依赖，约束 Torch 版本保持不变。来源为官方 State 固定源码 9bbfe78a434a55205e4de834e1ea99f85f7a3add，不安装整个 arc-state 的训练／评估依赖树，实际导入与输出需在 Slurm 验证。依赖安装、wheel 构建均经 Slurm，缓存只写任务 cache/uv。保存完整 freeze 和 pip check；GPU kernel 与模型加载另做有卡作业，不能以安装成功代替推理成功。

安装 2819 已终止 exit_code=1：uv 从该 CUDA 索引解析 nvidia-cuda-cupti-cu12==12.8.57 时报告远端 ZIP 读取失败，未完成 Torch 安装。索引中 CUDA 依赖链接指向 pypi.nvidia.com；这不是发布者文件损坏的证明。修正为 configs/torch-cu128-wheel.json 的官方索引所列 Torch 直接 wheel URL／SHA-256，其余依赖从 PyPI 解析，固定版本仍为 2.7.1+cu128。实际目标环境继续复用已记录的 .venv-fm；不删除缓存、环境或更换系统配置。

完整 Torch wheel 的官方索引 SHA-256 为 0b64f7d0a6f2a739ed052ba959f7b67c677028c9566ce51997f9f90fe573ddaa，官方文件 HEAD 长度为 1039245529 字节，支持 ranges。先用共享精确范围下载器保存到 cache/fm-wheels 并验证总摘要，再将该本地 wheel 交给 uv；这同时允许下载中断恢复，不依赖安装器的远端 ZIP 元数据读取。仍未完成实际 CUDA 安装／kernel 验证。

2823 已完成该 Torch wheel 的完整校验，SE-100M 三个模型资产亦由 2822 完整校验成功，尚待 CUDA 依赖安装完成。2827 已实际验证 USTC／TUNA 的同一 cupti wheel，完整官方摘要匹配，分别约 6.02／7.16 秒。下一轮只对本任务安装命令显式选择 https://mirrors.ustc.edu.cn/pypi/simple/，保留相同包版本／Torch 约束和原环境，记录 package_index，不设置全局 pip/uv 配置。旧安装必须先确认已终止，不能两个进程同时写 .venv-fm。

实际运行时验收（Slurm 2837，源码 cec8baf，06:57:24–06:57:25 UTC，exit 0）：复用 2832 已安装包及 2835 完整校验的官方源码归档，pip check 通过，完整 freeze 保存为 logs/fm-runtime-freeze-2837.txt。Python 3.12.16、torch 2.7.1+cu128、NumPy 2.2.6、SciPy 1.15.3、pandas 2.2.3、h5py 3.13.0、lightning 2.5.1.post0、safetensors 0.5.3。安装索引为 task-local USTC，源码固定 9bbfe78a434a55205e4de834e1ea99f85f7a3add；未改 CPU 环境或系统。下一步单卡 kernel smoke 与原生 SE 严格加载另验。

实际 kernel 验收（Slurm 2838，源码 6c109a2）：RTX 5090、sm_120、BF16 GEMM／SDPA 均有限，SDPA 相对 CPU FP32 最大绝对误差 0.007992625，小于预设 0.04；已编译架构包含 sm_120。该阶段约 0.280 秒、峰值 CUDA 分配 22155264 字节，只代表合成 kernel。后续原生 SE 严格加载因蛋白表未注册拒绝，组合总作业 exit 1，不能称为编码完成。

原生模型验收：2840 的 32 细胞和 2841 的 12163 细胞全部有限／行序通过，142 张量 strict=True、19790 行蛋白表逐值一致，BF16 RTX5090 峰值 CUDA 分配 1445530112 字节。全量编码 45.686 秒、包含加载 68.086 秒，未运行 ST 适配训练；训练显存与成本不能据此推断。Transformer／历史 vci 导入链仍待单独验证。

ST 依赖追加计划：复用已记录 .venv-fm，通过 install_fm_runtime.py --profile st 安装 configs/requirements-state-transition.txt；在原固定 SE 依赖上仅增加 Transformers 4.52.3，符合固定 State pyproject 的 >=4.52.3 范围，官方发行见 https://pypi.org/project/transformers/4.52.3/ 。原发布 checkpoint 未启用 LoRA，因此本阶段不需要额外 PEFT；不更改 Torch 2.7.1+cu128、CPU 环境或全局包配置。通过单独 Slurm 作业安装并重新保存 pip check／freeze／版本；安装正常退出后才进行原生 ST 合成 forward/backward，不与 GPU 训练并发修改环境。

实际 ST runtime 2843（e3b9aef，08:04:34–08:04:37 UTC）exit 0，pip check／freeze／固定版本通过，新增 Transformers 4.52.3、tokenizers 0.21.4、huggingface-hub 0.36.2、hf-xet 1.8.0、regex 2026.12.2。2844 原生 ST GPU 检查 exit 0（08:07:09–08:07:17 UTC）：95 张量严格加载且每值一致，109871322 唯一参数／85295322 可训练；32×2058 latent 与32×2000 gene 输出有限，backbone 梯度非零且有限，合成 forward/backward 约 0.355 秒、峰值 CUDA 819894272 字节。只是合成检查，未进行任务训练或预算结论。

- 2026-12-03T20:55+08:00：传输辅助使用本地既有F:/Anaconda/python.exe 3.12.7与Paramiko 4.0.0，无安装或环境修改。仅作SSH已授权认证／known_hosts核验与SFTP，不执行真实数据预处理；CPU与FM科学环境不变。固定公钥信任沿用现有known_hosts，拒绝未知／变化的主机key，不输出或复制私钥内容。

## 2026-12-04T02:32+08:00：独立Geneformer原生环境计划（尚未创建）

实测State .venv-fm为6.8GiB、cache/uv为6.9GiB、Torch文件nlink=2且同设备66306。
因此放弃尚未执行的.pth overlay设想，使用已有Python3.12.16通过python -m venv
创建独立.venv-gf，include-system-site-packages=false。uv0.13.12以显式hardlink
复用已验证CUDA Torch2.7.1+cu128及缓存不可变wheel文件，新旧Transformers各自安装，
不执行旧环境的pip/uv安装，不直接编辑共享库文件。

依赖使用configs/requirements-geneformer-runtime.txt，18个新增固定版本已从官方PyPI
逐项核验存在/支持Python3.12；保留原NumPy2.2.6/SciPy1.15.3/pandas2.2.3等核心版本。
原生源码要求Transformers==4.46，此独立环境固定4.46.0/tokenizers0.20.3；State保持
4.52.3/0.21.4。通过当前计算作业内验证的回环SOCKS设置进程级代理，安装索引显式
选USTC或官方PyPI，不改任何全局配置。uv已支持SOCKS（官方issue4227于2024年完成）。

创建前核对所有路径在任务目录、剩余HPO每项0.6GiB、未落盘模型字节及新环境1.5GiB后
至少余8GiB；旧环境freeze与选定核心代码/metadata哈希在安装前后对比。bootstrap记录
先落盘，失败只凭该记录恢复本任务环境，不覆盖已有目录。实际包freeze/pip check、
原生包导入/GPU加载/输出一致性分别验收；依赖安装成功不代表模型比较成功。

- 2026-12-04T03:05+08:00：3013实际exit1，USTC索引的计算节点代理HEAD返回403，发生在python -m venv之前，无bootstrap记录、未执行安装。换已有CLI支持的官方PyPI索引重排，不变更任何依赖版本或默认安装安全门禁；原State环境未被写入。先核对无活跃写入和目标目录，再创建新环境。
- 2026-12-04T04:10+08:00：3022实际包端点实测USTC direct 200/142084字节/0.378秒，与代理页SHA相同；USTC root HEAD403不能证明安装不可用。下一隔离安装改为显式 `--network-mode direct --index-url https://mirrors.ustc.edu.cn/pypi/simple/`，进程内清继承代理/NO_PROXY=*，创建前仍验证实际包页。`.venv-gf`固定Python/Torch/18依赖、hardlink缓存、磁盘/旧State前后指纹和bootstrap门禁不变；新失败不覆盖部分环境，凭确切bootstrap恢复。旧计划PyPI代理未提交，不因其root检查重复占联网作业。

- 2026-12-04T05:23:45+08:00：GF runtime3025已独立exit0，源码14a12d6、16.9225秒；direct USTC创建Python3.12.16 .venv-gf，Torch2.7.1+cu128/Transformers4.46.0/tokenizers0.20.3/NumPy2.2.6/SciPy1.15.3/pandas2.2.3/scanpy1.10.4/datasets3.1.0/peft0.13.2/bitsandbytes0.48.2，pip check/freeze及旧State完整freeze+六核心指纹均通过。原生GF package/source安装、模型加载和GPU输出仍未验收；没有就地改State环境。

- 2026-12-04T09:45:06+08:00 原生Geneformer包3050成功（原setup离线nodeps/no-build-isolation/no-index），版本0.1.0、26个安装Python/PKL逐成员源SHA相同，原生TranscriptomeTokenizer/EmbExtractor导入通过；State完整freeze/核心源码指纹不变。运行记录config SHA121bc9a0c1aaea82f3a956ea9e542ca1d99b2ccf4c058441fc7f74852f748aaa。癌症104M权重仍SFTP分片，未全模型采用或推理。
- 2026-12-04T13:49:28+08:00 新增scripts/slurm_gf.sh仅调用已验收.venv-gf/bin/python，沿用3025/3050完整版本/freeze；未创建、安装或修改任何环境。默认CPU2/8G/20min，离线HF并记录源commit及持久退出。原生输入准备调用固定安装的V1/V2 tokenizer及各自字典，不在State环境混装版本。本地仅5项tiny合成测试使用既有F:/Anaconda Python（pandas3.0.0/datasets4.4.2，native/AnnData IO为stub），不冒充服务器3.1.0的原生集成验收。
- 2026-12-04T17:15:03+08:00 本地EMixed native oracle：发现预先存在F:/R-language/R-4.5.2/bin/Rscript.exe（R4.5.2，x86_64-w64-mingw32），未安装/更改全局包。仅tiny合成夹具调用已完整SHA验证的外部原作者EM_algo.R；只用base R，无额外R包。Python仍为既有F:/Anaconda环境，只做微型测试/资源字节及H5头schema，不进行本地真实生物拟合。子R进程LC_ALL=C避免既有Windows C.UTF-8启动警告，不修改系统locale。服务器R在先前PATH检查缺失，尚未发现其他prefix或创建R环境；后续真实计算仍Slurm，不能把本地R可用当服务器环境就绪。
- 2026-12-04T17:32:30+08:00 服务器只读前置检查：标准四处Rscript路径、PATH及Conda登记的1个prefix均未发现可执行Rscript；Conda为/usr/local/bin/conda且pkgs无r-base缓存。未创建或安装任何新环境，未写其他任务环境。EMixed原生R真实比较因此尚未提交；现有Python/GPU环境不受改动。后续需要task隔离Linux R，先遵守Python虚拟环境创建/记录规则；不可用本地Windows R跑真实生物输入作为替代。

- 2026-12-04T18:03+08:00 独立Linux R环境计划（尚未配置）：服务器Ubuntu22.04.5，gcc/gfortran11.4但缺bzip/lzma/PCRE开发头；已有运行时bz2/lzma/PCRE2/ICU70/图形库可用，BLAS/LAPACK缺失。不走系统apt安装或源码编译，选apt元数据固定的OS匹配r-base-core4.1.2-1ubuntu2（26,022,488B，SHA2e698743f3ef84eeede0b9da07278baa74717a725863e626112acd1b2ddebea2）、libblas3/liblapack3 3.10.0-2ubuntu1。先以已有任务Python创建.venv-emixed-r，再将验证过的.deb解包于其私有runtime，修复仅该prefix内部的Debian绝对配置链接并生成专用Rscript启动器。不运行sudo/apt install，不写/etc或/usr，不新增CRAN包。只用base R；R4.1.2符合原包R>=2.10，实际版本和native微型等价必须另验，不能沿用本地4.5.2版本声明。Slurm内显式验证具体Ubuntu资源端点，direct失败不得假设计算节点回环1080可用。下载缓存/venv/runtime全部ignored，保留8GiB空闲。

- 2026-12-04T10:12Z 3196实际Slurm完成全部三包direct下载及publisher SHA，未使用计算节点回环代理；但任务Python3.10缺ensurepip，python -m venv默认bootstrap失败，未解包R/未bootstrap completed。新入口明确--without-pip，仅建立隔离目录、不在其中安装Python包，生物控制器仍已验.venv。旧partial .venv-emixed-r仅在核实3196 durable exit1/原source及无runtime/completed/bootstrap后移至同任务.venv-emixed-r.failed-3196保留，然后Slurm新建正式目标；不动系统apt/Python/FM环境。
- 2026-12-04T14:06Z：原生R3211实际exit0，R4.1.2/BLAS/LAPACK3.10.0、3处ldd无missing、matrix solve和未改作者tiny最大误差8.1394e-13均通过，runtime1.1493秒，completed SHA bc2e2aa78cc5cd5ba6bc4e028f77b69aa4610b522a42ae0f430badad1d2738f5。原环境未改，旧failed-3196保存；两个真实EMixed任务3212/3213已全6/8fold提交06a8a6e，无真实结果采用。
- 2026-12-04T14:57Z：本轮审计复用既有服务器私有.venv-emixed-r（R4.1.2、BLAS/LAPACK3.10.0，3211验收）及CPU.venv，不安装任何依赖或修改全局R/Python。微型本地R4.5.2测试只用base R，子进程LC_ALL=C；脚本输出原UTF文本元数据，真实矩阵只Slurm。

- 2026-12-05T03:36:29.360398+00:00 No environment created or packages installed this phase. Server authorNNLS3301/3302 reuse exact existing .venv-gf without GPU; package3300 uses existing .venv. Local tiny architecture tests reuse F:/Anaconda Python, disable optional unrelated Transformers backends with process-local USE_TF=0/USE_FLAX=0 for the rerun only; no global environment setting changes. No genuine bio data/model tensor parsing locally.

- 2026-12-05T14:27:07.788918+00:00 Lineage source uses existing numpy/scipy/pandas/h5py only; no new environment created or packages installed. LocalF:/Anaconda/python.exe tinyfixturespasswithpandasoptionalacceleratorversionwarnings. Serverjobswillreuseexistingtask.venvandrecordactual4packageversionsintheirimmutableconfig;h5pyreadsonlyobs,notRNA-X. Actuallargehashes/biologicaltableworkmustSlurm.

- 2026-12-05T14:42:45.901827+00:00 CORRECTION/PLAN after3473importfailure:statistics.venvhasnopandas;firstjobexit1beforedatareadretained. CreateNEW.venv-lineageusingexistingmanagedPython3.12.16via.venv-fm/bin/python -mvenv --without-pip (noFMpackageimports/changes). Installnumpy2.2.6/scipy1.15.3/pandas2.2.3/h5py3.13.0 fromexistingtaskUVcacheoffline,onlybinary/hardlink,noglobal/siteoverlay/noTorch. Recordexactcreation/uvargv/freeze/uvpipcheck/actualversionsbeforefreshisolatedSlurmreplay. Originalstatistics/FM/GFenvsunchanged. CPUwrapperunchanged;itsbasepythononlyexecvisolatedinterpreterviaexplicitreceiptarglist.

- 2026-12-05T14:46:23.337897+00:00 ENVREPAIR resumeplan:3473baseimportfailureretained;.venv-lineagewasalreadycreatedbyrecordedtaskbutfirstofflineinstallfailedbeforereplay. Do not recreate. Validateexactprivatevenv/receipt/source;dry-runofflinePyPIthenexistingUSTCnamespacefromFMcacheandretainstderr. Ifcachemetadataunavailable,oneboundedonlineonly-binaryinstalloffixednumpy2.2.6/scipy1.15.3/pandas2.2.3/h5py3.13.0viaexplicitSOCKSproxy/USTCpermitted,noFMenvchanges. Recordallcommands/errors/freeze/uvpipcheck/versionsbeforeisolatedSlurmreplay. CPUwrapperunchanged;basepythononlyexecvisolatedinterpreter.

- 2026-12-05T15:13:23.885904+00:00 ACTUAL lineageenvaccepted:created2026-12-05T14:43:04.462272ZusingmanagedCPython3.12.16 -mvenv --without-pip .venv-lineage;defaultPyPIofflinecachelookupfailed,butsamecacheunderoriginalUSTCindexresolved7packagesoffline/5ms andhardlinked28ms. Actualnumpy2.2.6/scipy1.15.3/pandas2.2.3/h5py3.13.0/python-dateutil4.0.0/pytz2026.6/tzdata2026.6;uvcheckallcompatible.Fullfreezeinconfigs/requirements-lineage-observed-v1.txt andadoptedenvironment.json.3475actuallyimported/processedLARRYunderthisenv,basewrapperonlystdlibexecv. No originalCPU/FM/GFenvpackagesmodified,nofreshnetworkinstallorcompilation.
