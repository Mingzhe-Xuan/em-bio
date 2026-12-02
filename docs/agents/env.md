# 环境记录

## 本地检查

2026-12-03：Windows PowerShell；现有 Python 为 `F:\Anaconda\python.exe`，Python 3.12.7，PyTorch 2.11.0+cpu。NumPy、SciPy、pandas、scikit-learn、h5py、requests 可用；anndata、scanpy 不可用。现有 pandas 导入报告 numexpr／bottleneck 可选依赖版本警告。避免直接修改这一共享环境；后续实验优先隔离环境。

用户可提供最多一张 32GB RTX 5090；尚未在目标机器确认设备、驱动、CUDA 或显存占用。

## 服务器环境

尚未创建。创建前必须先记录 `python -m venv` 的任务专用路径和安装方案；创建后记录 Python、依赖和 CUDA 构建版本。配置／安装属于轻量操作，训练、预处理、评测和明显编译负载必须通过 Slurm。
