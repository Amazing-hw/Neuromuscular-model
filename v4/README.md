# v4 · 腕部 sEMG 频谱输入与 emg2pose 迁移

v4 在预训练、微调和评估时在线计算频谱。默认同时训练波形与频谱两套模型，比较外部四源能否在已有 emg2pose 预训练的基础上继续降低姿态误差。两套模型各有 **3,626,148 个下游可训练参数**，都以 50 Hz 预测 20 个关节角，每个 5 秒窗独立起始，不提供真实初姿。

| 组别 | 自监督预训练语料 | 下游 |
|---|---|---|
| A | 随机初始化 | 仅用 emg2pose 标注监督训练 |
| B | emg2pose 训练集 EMG | emg2pose 微调 |
| C | 打字、离散手势、手写、腕角的训练 EMG | emg2pose 微调 |
| D | B 和 C 的全部训练 EMG | emg2pose 微调 |

[方法、文献依据与判读](docs/RESEARCH.md) · [五源数据与转换指南](docs/DATA.md) · [原服务器配置](configs/previous_server.yaml) · [可迁移路径模板](configs/v4.yaml)

## 直接复用原服务器的 H5

使用原来的单节点 Linux 服务器和 Python 环境。准备已转换的 H5 根目录、官方划分 CSV、匹配的冻结索引 JSON。目录结构与 v2/v3 一致，频谱按训练批次在设备上计算。项目版本 v4 和索引版本相互独立，旧版 v3 索引可以直接读取。

在原来能加载 `run_env.sh` 的目录执行。把 `/path/to/v4` 替换为解压后的 v4 目录；若原环境已激活，也可手工将 `EMG_WORK` 导出为包含 CSV 与 JSON 的绝对目录。

```bash
source pose_study_work/run_env.sh
export EMG_WORK="$(cd "${WORK:-pose_study_work}" && pwd -P)"
cd /path/to/v4
export CUDA_VISIBLE_DEVICES=1,3,6    # 按实际空闲卡号修改
cp configs/previous_server.yaml study.local.yaml
"${PY:-python}" -c "import torch, lightning, hydra; print(torch.__version__, torch.version.cuda, torch.cuda.device_count(), torch.cuda.is_bf16_supported())"
```

**复制配置只需一次。** 检查 `study.local.yaml`。默认 H5 根为 `/media/SSD6/personal/emgfmdata`，读取 `$EMG_WORK/splits.release.v3.csv` 和 `$EMG_WORK/pose_transfer_release.v3.json`，新结果写入 `$EMG_WORK/results-emg2pose-v4`。`training.trainer.devices` 填写本次使用的卡数，支持 1–8 张。模板用 3 张可见卡、BF16 混合精度、每卡 16 个窗、梯度累积 4 次，名义全局批量为 192。若只使用物理卡 5，设置 `CUDA_VISIBLE_DEVICES=5` 和 `devices: 1`。

```bash
"${PY:-python}" run_pipeline.py --config study.local.yaml --plan
"${PY:-python}" run_pipeline.py --config study.local.yaml --check-data
```

- `--plan` 展开作业并检查配置，不访问训练数据。按默认模板应得到 **18 个预训练、48 个监督训练和 48 个测试作业**。作业按顺序运行，每项单独使用配置的 GPU。
- `--check-data` 在 CPU 上检查已有的清单、索引和 H5 头。每个来源读取一个训练样例，检查所有请求的前端及长窗目标是否有限，核对 B+C=D 的窗口数，并报告评估窗口指纹。1 秒输入的 `waveform`、`spectral` 都应为 `[50,16,40]`，`wide100` 为 `[10,16,9]`。检查覆盖时不计算测试误差。
- 沿用原服务器冻结数据与 5 秒评估窗时，历史预期为 **28,612 条记录，测试 6,167 条记录、69,573 个窗口、178 名用户、678 个会话**。该数字用于对照同一份历史数据。

确认数据和可见卡后，在同一个终端执行一次主进程。Lightning 自动派生各卡的训练进程。已有调度器分配卡时沿用其可见卡设置，并按单节点、单任务启动协调进程。

```bash
"${PY:-python}" run_pipeline.py --config study.local.yaml
```

中断后执行同一条命令。脚本按数据、配置、代码和检查点摘要复用已完成作业。全遍历 SSL 从已核验完整轮次的 `last.ckpt` 恢复。不可复用的中断产物会移入 `interrupted/`。改变前端列表、卡数、训练参数或实验代码时，请换一个 `output`。同一目录由一个主进程占用。

## 新环境或新数据

使用 Python 3.10+ 和与服务器驱动匹配的 CUDA 版 PyTorch。在 v4 目录中安装依赖并复制路径模板。

```bash
python -m pip install -r requirements-train.txt
cp configs/v4.yaml study.local.yaml
```

根据[数据指南](docs/DATA.md)替换 `output`、`data`，保留模板的 `study` 与 `training`。可从五种原始格式、已有 canonical H5 与官方划分参考文件、或已有 CSV 与索引启动。若还需生成索引，先使用 `--plan` 再正式运行，入口会自动准备数据。`--check-data` 需要清单与索引已经落盘。路径相对于所用 YAML 解析。只做格式转换时可单独安装 `requirements.txt`。

## 选取实验

| 配置 | 含义 |
|---|---|
| `study.frontends: [waveform, spectral]` | 主对照。波形和联合频谱输入分别运行 A/B/C/D。每个前端在自己的 A 组从随机初始化开始 |
| `study.input_target: wide100` | 所有前端共享同一重建目标。可独立改为 `patch` 或 `band100`，另开输出目录 |
| `study.seeds: [0, 1, 2]` | 各组按相同种子配对 |
| `study.label_fractions: [1.0, 0.1]` | 全标注和按会话选取的 10% 标注。两档共享同一预训练权重。每档使用完整验证集和测试集 |
| `study.ssl_epochs: 3`、`pose_steps: 20000` | 完整遍历选中语料三轮。每组监督训练上限 20,000 步 |
| `study.external_fractions: [1.0]` | 默认使用外部全量。改为 `[0.1, 0.3, 1.0]` 即可为每个前端增加 C 组嵌套会话规模曲线，另设 `fixed_compute: true` 增加固定步数曲线 |
| `study.optimize: false`、`tune_steps_lrs: []` | 锁定输入对照的训练协议。若研究目标选型，单独使用 [旧目标选型模板](configs/pipeline.yaml) 和新的输出目录 |

只跑频谱版时设 `frontends: [spectral]`。首次小规模排查可用 `seeds: [0]`、`label_fractions: [1.0]`。这仍会完整遍历入选数据。无需服务器数据的快速验收见下文。频谱矩阵要求 `patch_samples: 40`，各窗长是 20 ms 的整数倍，长窗重建至少需要 300 ms 的 SSL 输入。默认 SSL 窗为 1 s，步长 0.5 s。

建议先跑主对照。要区分各类特征的贡献，可在独立配置中把 `study.frontends` 改为 `[waveform, logspec, triband, mpf_local, mpf_log, spectral]`。六种输入会使总算力需求增加，尤其 `mpf_log` 需做多次矩阵分解。`frontends` 非空时由矩阵配置控制输入，一份配置只使用一种重建目标。

## 从哪里读结论

打开 `$EMG_WORK/results-emg2pose-v4/reports/index.md`。所有模型先完成验证，再将验证用户等权 MAE 最低的检查点及其 SHA-256、预定测试列表写入 `frozen_recipe.json`，随后逐项测试。以下文件都在 `reports/` 中。

| 文件 | 用途 |
|---|---|
| `input-effects-labels-1.md` | 全标注 A/B/C/D 的 MAE、每个种子的配对收益、用户等权收益、区间和差中之差 |
| `input-effects-labels-0.1.md` | 同一分析在少标注条件下的结果 |
| `waveform-paired-labels-1.md`、`spectral-paired-labels-1.md` | 每种输入下各组的 MAE、RMSE、训练预算、用户和泛化子组 |
| `<前端>-scale-C-full-pass.md` 和 `<前端>-scale-C-fixed-steps.md` | 开启相应规模曲线后生成 |

优先检查频谱组的 `B-D`，再看 `Δ(B-D)` 和 D 的绝对 MAE。差中之差为正说明频谱条件下外部数据的观测增益更大；若 B 退化，差值也可能扩大。`A-C` 和 `Δ(A-C)` 用于判断纯外部迁移。比较具体模型时，请对齐关节角元素加权和用户等权两种口径。逐窗导出和官方正向运动学评估见 [landmark 指南](docs/POSE_LANDMARKS.md)。

## 复用五源编码器

以下代码在 v4 目录运行，使用默认原服务器配置，从最佳姿态评估之前的 D 组 SSL 权重提取编码器。模型接收按冻结训练 RMS 缩放的单腕数据，内部完成相同的频谱计算。

```python
from pathlib import Path
import os
import json
import h5py
import torch
from semg_fm.pose_transfer.model import TransferEncoder

out = Path(os.environ["EMG_WORK"]) / "results-emg2pose-v4"
recipe = json.loads((out / "reports/frozen_recipe.json").read_text(encoding="utf8"))
study = recipe["study"]
root = out / "jobs" / f"full-{study['ssl_epochs']}ep"
root = root / "spectral"
objective = recipe["method"]["objective"]
if objective != "reconstruction":
    root = root / objective
ssl = root / "D" / f"seed-{min(study['seeds'])}" / "ssl"
saved = torch.load(ssl / "checkpoints/last.ckpt", map_location="cpu", weights_only=False)
encoder = TransferEncoder(**saved["hyper_parameters"]["model_config"])
encoder.load_state_dict({k.removeprefix("encoder."): v for k, v in saved["state_dict"].items()
                         if k.startswith("encoder.")}, strict=True)
encoder.eval()

worker = json.loads((ssl / "pipeline-worker.json").read_text(encoding="utf8"))
prepared = json.loads(Path(worker["data"]["prepared"]).read_text(encoding="utf8"))
samples = round(worker["data"]["window_ms"] * 2)  # 2 kHz，默认一秒
row = next(r for r in prepared["records"]
           if r["task_id"] == "pose" and r["selected_split"] == "train"
           and any(end - start >= samples for start, end in r["segments"]))
start = next(a for a, b in row["segments"] if b - a >= samples)
with h5py.File(Path(worker["data"]["root"]) / row["path"], "r") as f:
    window = torch.from_numpy(f["signal/emg"][start:start + samples]).float()
scale = torch.as_tensor(prepared["scales"][f"{row['dataset_id']}/{row['task_id']}"], dtype=window.dtype)
x = window.unsqueeze(0) / scale
with torch.inference_mode():
    tokens = encoder(x)  # 默认 [1, 50, 256]，按 20 ms patch 的末时刻对齐
```

## 复核环境和代码

```bash
python -m pytest -q tests/test_spectral_input.py tests/test_mpf.py tests/test_frontend_study.py
python -m pytest -q
```

第一条覆盖频带、数值、被遮挡值扰动、因果性、精度、五源合成数据端到端训练与恢复复用。具备相应 GPU 时还会执行 CUDA BF16 前向和反向检查。第二条包含历史回归测试。可选的官方正向运动学测试需要 `EMG2POSE_OFFICIAL_ROOT` 指向官方 emg2pose 仓库。合成数据的损失和误差只用于核对代码流程。
