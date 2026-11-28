# Meta 16 通道腕部 sEMG 预训练与 emg2pose 迁移

这个项目回答两个问题。只从打字、离散手势、手写和腕角信号学习的编码器，能否迁移到手部姿态估计？再加入 emg2pose 训练部分的无标签 EMG，能否进一步降低误差？下游统一使用 emg2pose 的标注训练轨迹微调，输出 20 维关节角，在同一官方测试划分和同一批窗口上比较。

| 组别 | 编码器的自监督预训练数据 | 下游对照的含义 |
|---|---|---|
| A | 随机初始化，直接监督训练 | 同架构的纯监督基线 |
| B | emg2pose 训练集 EMG | 同域预训练的收益 |
| C | 外部四类训练集 EMG | C 对 A 检验跨数据集迁移 |
| D | B 与 C 的全部训练集 EMG | D 对 A 检验五源预训练，D 对 B 衡量加入外部数据后的整体变化 |

实验设计、网络与损失、数据规模曲线、配对统计和论文结论的适用范围见[研究方案](docs/RESEARCH.md)。五种原始格式、统一 H5、官方划分文件和输入配置示例见[数据指南](docs/DATA.md)。

## 直接复用上一轮服务器的 28,612 份 H5

上轮报告使用 `/media/SSD6/personal/emgfmdata/` 下的 canonical H5，以及当时工作目录里的 `splits.release.v3.csv` 和 `pose_transfer_release.v3.json`。本轮从原 H5 的训练窗口在线计算频谱目标，直接读取这两份冻结文件，输出到 `$EMG_WORK/results-emg2pose-spectrum/`。[旧数据配置](configs/previous_server.yaml)

先在上次能够执行 `source pose_study_work/run_env.sh` 的目录激活原环境。将下面的代码目录替换为本次解压位置。如果数据挂载点变了，在配置文件中修改 `data.root`，保留 canonical 下原有的相对路径结构。

```bash
source pose_study_work/run_env.sh
export EMG_WORK="$(cd "${WORK:-pose_study_work}" && pwd -P)"
cd /path/to/emg2pose-end-to-end
"${PY:-python}" run_pipeline.py --config configs/previous_server.yaml --check-data
"${PY:-python}" run_pipeline.py --config configs/previous_server.yaml --plan
```

`--check-data` 在 CPU 上核对官方 CSV、冻结索引和 H5，实际读取五类来源的归一化训练窗和 pose 监督训练、验证样例。启用频谱选型时还会生成样例的 `wide100`、`band100` 目标并检查有限性，一秒窗默认的形状分别为 `[10,16,9]` 和 `[10,16,4]`。输出包括 B、C 各规模和 D 的窗口数、预期更新数，以及测试集的覆盖数与窗口指纹。v3 索引的标量或逐通道 RMS 均可复用，时钟沿用原索引。

在原报告的数据和默认 5 秒评估窗下，预期 `records` 为 **28,612**，`pose.test` 为 **6,167 条记录、69,573 个窗口、178 名用户、678 个会话**。对照上次报告确认数据挂载和覆盖后，用同一配置正式运行。默认继承完整实验矩阵，使用 3 张可见卡；卡数变化时修改 `training.trainer.devices`。

```bash
"${PY:-python}" run_pipeline.py --config configs/previous_server.yaml
```

## 在服务器运行

以下命令在解压后的项目根目录执行，示例使用单节点 Linux 和 Bash。项目需要 Python 3.10 或更高版本，下面使用 Python 3.11 虚拟环境。若已有集群提供的 PyTorch/CUDA 环境，直接在该环境内安装训练依赖，并核对当前作业可见的设备数。

```bash
python3.11 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements-train.txt
python -c "import torch, lightning, hydra; print(torch.__version__, torch.version.cuda, torch.cuda.is_available(), torch.cuda.device_count())"
cp configs/pipeline.yaml study.local.yaml
```

训练依赖包括转换所需的 h5py、PyTables、pandas，以及 PyTorch、Lightning 和 Hydra。服务器需要与驱动兼容且启用了 CUDA 的 PyTorch。只做独立 H5 转换时可单独安装 `requirements.txt`。

### 1. 选择数据起点

编辑 `study.local.yaml` 的 `output` 和 `data`。三种起点使用同一个启动命令。相对路径以这份 YAML 所在目录为准，`output` 应指向本次研究专用的可写目录。

| 手头的数据 | YAML 中的 `data` 字段 | 首次运行会完成的工作 |
|---|---|---|
| 五种原始 H5 与官方划分参考文件 | `root` 指定 canonical 输出根，填写五个 `raw` 目录及 `references`，把 `manifest`、`prepared` 设为 `null` | 五个转换器生成统一 H5，按官方清单划分，建立训练索引 |
| 已转换的 H5 与其 `manifest.csv` | `root` 指向 canonical 根，填写 `references`，把 `raw`、`manifest`、`prepared` 设为 `null` | 复用 H5，生成官方划分与索引 |
| 已有官方划分 CSV，可另有冻结索引 | `root` 与 `manifest` 分别指向 canonical 根和官方划分 CSV，已有匹配索引时填写 `prepared`，把 `raw`、`references` 设为 `null` | 核对已有索引，或根据官方划分建立索引 |

模板默认采用第三种方式。转换器生成的 `root/manifest.csv` 是记录清单，第三种方式需要带有 `release_split` 等字段的官方划分清单。原始输入需要五个独立的目录，并与 canonical 根分开。打字会话的两只腕会共用划分。可从[三种输入方式的 YAML 与官方参考文件说明](docs/DATA.md)复制对应配置。

### 2. 指定卡数并预览

在自己的 Linux 服务器上，从一个终端执行一次 `python run_pipeline.py`，Lightning 会启动各张卡上的训练进程。在配置文件的 `training.trainer.devices` 中填写本次实际使用的 GPU 数量，支持 1 至 8 张。模板使用 `devices: 3`、`precision: bf16-mixed`。下面假设要使用的物理卡是 1、3、6，请按实际空闲卡号替换。

```bash
export CUDA_VISIBLE_DEVICES=1,3,6
python run_pipeline.py --config study.local.yaml --plan
```

预览校验训练配置，列出可预先确定的训练、测试及报告，并标明需要验证集决定的分支。启用三个频谱目标的比较时，请保持 `training.model.patch_samples: 40`（2 kHz 下的 20 ms），SSL 窗至少包含三个完整的 100 ms 目标组。数据文件由 `--check-data` 或正式运行核对。单卡使用 `devices: 1`。分到整台 8 卡服务器时使用 `devices: 8`，同时让相应的 8 张卡可见。默认每卡批量 16、梯度累积 4 次，3 卡时名义有效批量是 192。调整卡数后记录实际设置，同一组配对实验共用一套设置。

### 3. 执行与恢复

```bash
python run_pipeline.py --config study.local.yaml
```

入口依次准备数据、预训练共享编码器、微调姿态模型、按完整验证集选择模型后冻结方案，再执行测试和汇总。各标注比例共享同一来源、同一种子和同一目标下的预训练编码器。程序自动调用底层训练及比较脚本，完整流程只需这一条命令。

中断后在同一个 `output` 上重跑相同命令。已完成作业会核对配置和产物摘要后复用。中断的训练若保有可恢复的 `last.ckpt`，会继续训练。需重做的未完成尝试可保存在 `output/interrupted/`。同时启动的两个主进程不能占用同一个输出目录。改变数据、实验设置或影响权重的代码时，给新研究指定另一个 `output`。

如果服务器由 Slurm 管理，可以按单节点、一个任务申请所需 GPU（例如 `--nodes=1 --ntasks=1 --gres=gpu:3`），沿用调度器设置的 `CUDA_VISIBLE_DEVICES`，令 `devices` 匹配分配卡数，在作业内执行同一条 Python 命令。

## 调整实验范围

| 配置项 | 模板默认设置与含义 |
|---|---|
| `study.seeds` | `[0, 1, 2]`。各组使用相同训练种子配对 |
| `study.label_fractions` | `[1.0, 0.1]`。按训练会话选择 emg2pose 监督数据，全部预算使用完整验证集与测试集 |
| `study.external_fractions`、`subset_seed` | `[0.1, 0.3, 1.0]`、`0`。C 组在外部各来源内按原始会话构造嵌套子集，记录实际样本量 |
| `study.ssl_epochs`、`pose_steps` | 完整遍历各组入选的预训练窗口 3 轮，固定监督配方上限 20,000 步。大语料可使用更多预训练更新 |
| `study.fixed_compute`、`fixed_ssl_steps` | 默认补充计算预算对照，按 40,000 次 SSL 更新比较 C 的不同数据量 |
| `study.optimize` | 默认在 C 的外部全量 SSL、完整 pose 监督下，以验证用户等权 MAE 比较三个频谱目标，保持同一直接角度读出。`false` 仅运行原 20 ms 目标和已请求的基准研究 |
| `study.tune_steps_lrs` | 默认向 A/B/C/D 提供相同的两组“步数、学习率”候选，各组、各标注量独立在验证集选定 |
| `training` | 覆盖 Hydra 的 `trainer`、`data`、`model`、`optimizer` 等设置，详细默认值见 [Hydra 配置](configs/pose_transfer.yaml) |

只需第一轮四组对照时，可设置 `label_fractions: [1.0]`、`external_fractions: [1.0]`、`fixed_compute: false`、`optimize: false` 与 `tune_steps_lrs: []`。保留默认配置可同时运行规模曲线、低标签、算法消融和验证调参实验。明显缩短步数做本地调试时，也应令 `training.optimizer.warmup_steps` 小于各固定更新预算。

## 查看结果

从 `output/reports/index.md` 进入所有已生成的报告。

| 文件或目录（相对于 `output/`） | 读什么 |
|---|---|
| `reports/paired-labels-1.md`、`paired-labels-0.1.md`（同目录） | 同监督配方下的 A/B/C/D，MAE、RMSE、配对收益及用户等权分析。对照 MAE 减方法 MAE 为正，表示角度误差降低 |
| `reports/scale-C-full-pass.md`、`scale-C-fixed-steps.md`（同目录） | 完整遍历和固定更新数下，外部训练会话规模与迁移效果的关系 |
| `reports/validation-spectrum.md`、`reports/frozen_recipe.json` | C 组三个目标的完整验证成绩、方法冻结记录、检查点摘要和预定测试列表 |
| `reports/ablation-C-{patch-vs-wide100,wide100-vs-band100,patch-vs-band100}.md`、`reports/optimized-labels-*.md` | C 的三个配对频谱消融，以及把入选目标用于 B/C/D 后与 A 比较的最终性能 |
| `reports/frozen-target-matched-labels-*.md` | 长窗目标胜出且开启监督调参时生成。各组共用同一监督学习率和步数，用于和上表各组按验证集分别调参的结果对照 |
| `reports/optimized-scale-C-full-pass.md`、`reports/optimized-scale-C-fixed-steps.md` | 当较长目标胜出且配置多个外部池比例时，重做胜出目标的规模曲线。固定步数曲线另需启用 `fixed_compute`。若原目标胜出，直接读取 `scale-C-*.md` |
| `inputs/`、`jobs/` | 本次生成的划分与索引（若需要），各训练作业的 `fit_summary.json`、检查点、`protocol.json` 和测试的 `evaluation.json` |

全流程的验证选型和最佳监督权重都使用用户等权 MAE。测试同时给出按全部有效角度元素加权的 MAE、每用户及泛化子组结果。两个统计量的分母不同，比较模型时要对齐任务与口径。项目采用无真实初姿的 Regression；已知初姿的 Tracking 应单列。[Meta 原文 §3.3、表 4–5](https://papers.neurips.cc/paper_files/paper/2024/file/64f8884f6ba3d9ace5bb647c4f917896-Paper-Datasets_and_Benchmarks_Track.pdf#page=7)

训练目标的窗长、物理频率范围、读出开销和消融解释见[研究方案](docs/RESEARCH.md)。如需用 Meta 的正向运动学计算指尖和 landmark 距离，在新研究配置中设置 `training.export_predictions: true`，完成测试后使用 `python evaluate_pose_landmarks.py --help` 查阅独立评估命令和官方代码路径。导出逐窗预测会增加存储用量。

## 复用五源预训练编码器

完成后，D 组每个种子都有独立的五源 SSL 检查点。下例按冻结的目标选择权重，载入不含下游头的编码器，并演示一个单腕 emg2pose 窗的输入输出。路径按自己的研究目录修改。训练和下游正式评估均由入口自动执行，无需手工提取。

```python
from pathlib import Path
import json
import h5py
import torch
from semg_fm.pose_transfer.model import TransferEncoder

out = Path("/work/emg2pose-study")
recipe = json.loads((out / "reports/frozen_recipe.json").read_text())
study = recipe["study"]
root = out / "jobs" / f"full-{study['ssl_epochs']}ep"
objective = recipe["method"]["objective"]
if objective != "reconstruction":
    root = root / objective  # jobs/full-3ep/wide100/ 或 jobs/full-3ep/band100/
ssl = root / "D" / f"seed-{min(study['seeds'])}" / "ssl"
saved = torch.load(ssl / "checkpoints/last.ckpt", map_location="cpu", weights_only=False)
encoder = TransferEncoder(**saved["hyper_parameters"]["model_config"])
encoder.load_state_dict({k.removeprefix("encoder."): v for k, v in saved["state_dict"].items()
                         if k.startswith("encoder.")}, strict=True)
encoder.eval()

worker = json.loads((ssl / "pipeline-worker.json").read_text())
prepared = json.loads(Path(worker["data"]["prepared"]).read_text())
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

## 本地验收

```bash
python -m pytest -q tests/test_pipeline_e2e.py
python -m pytest -q
```

第一条使用五类合成原始 H5 和模拟官方格式的划分文件，从公开入口执行真实 CPU 优化，覆盖转换、A/B/C/D 配对训练、两档外部数据量、验证选型、测试报告以及二次执行时复用检查点。第二条运行随附测试。合成验收验证的是数据与训练链路。真实数据的迁移收益和 A100 多卡吞吐须由服务器运行结果确定。

另一次真实数据接入验收使用 15 条 canonical 记录和对应官方区间。按正式 1 秒 SSL 窗计算，pose、打字、离散手势、手写和腕角分别有 316、3,630、2,167、184 和 1,282 个可用窗口。监督训练、验证、测试分别有 30、36、3 个 5 秒窗。另从本地 182 份真实腕角文件各抽取开头、中段和结尾的时钟片段，546 段均能切出 1 秒窗。真实波形通过一次 CPU 前向及梯度有限性检查，全程未更新权重。旧服务器全库应另用上面的 `--check-data` 核对。

本次本地验证环境为 Python 3.13.5、PyTorch 2.14.0+cpu、Lightning 2.6.5、Hydra 1.3.6。另用双进程 CPU/Gloo 在五源合成数据上验证了 D 组预训练和梯度累积，两轮实际遍历 24 个窗口，完成计划的两次更新。CUDA、NCCL、BF16 和真实数据上的指标需在目标服务器验证。
