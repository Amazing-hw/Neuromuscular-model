# v5 · 从腕部肌电预训练到 emg2pose

用同一套 16 通道腕带的五类数据，检验跨任务预训练能否降低无真实初姿条件下的 20 关节绝对角 MAE。主实验使用波形输入，同时训练频谱纯监督基线。保留因果 Transformer、单向 GRU、20 ms 输出间隔和独立 5 秒测试窗。

[研究方法与损失函数](docs/V5_METHOD.md) · [实验设计与结果判读](docs/V5_EXPERIMENTS.md) · [五源数据说明](docs/DATA.md) · [原服务器配置](configs/previous_server.yaml) · [通用配置](configs/v5.yaml)

## 新增实验　比较三种编码器改动

要直接跑**时频双分支、环形电极注意力和多尺度时序编码**，请用 [结构实验配置](configs/architectures.yaml) 和 [完整操作说明](docs/V5_ARCHITECTURES.md)。五种默认结构各自包含 A/B/C/D，可扩展到全部八种组合。原服务器模板仍用于波形主线和损失消融。两套配置使用不同输出目录，共享原有 H5、CSV 和冻结索引。

已按下节设置 `EMG_WORK` 且当前目录为 `v5` 时，以下示例用四张可见 GPU 运行到验证集。先确认数据根目录正确。原主线和结构实验可独立执行。

```bash
python run_pipeline.py --config configs/architectures.yaml --devices 4 --plan &&
python run_pipeline.py --config configs/architectures.yaml --devices 4 --check-data &&
python run_pipeline.py --config configs/architectures.yaml --devices 4 --validation-only
```

比较结果写入 `$EMG_WORK/results-emg2pose-v5-architectures/reports/architecture_validation.md`。默认单种子用于筛选。若已固定实验方案，去掉 `--validation-only` 可按同一方案继续测试。需要更改结构列表、种子或预算时，指定新的 `--output`。

## 1　在原服务器直接运行

使用以前的 canonical H5、官方划分 CSV 和已冻结的预处理 JSON 即可。支持校验通过的 v3、v4 索引。无需改动旧数据或删除 v4 输出。把整个 `v5` 目录拷到服务器，在已经激活 PyTorch Lightning 和 Hydra 的环境中进入该目录。先核对以下三个路径。

| 输入 | 原服务器模板 |
|---|---|
| canonical H5 根目录 | `/media/SSD6/personal/emgfmdata` |
| 官方划分 | `$EMG_WORK/splits.release.v3.csv` |
| 冻结索引 | `$EMG_WORK/pose_transfer_release.v3.json` |

旧服务器 v3 索引使用 `data.gni_clock: auto`。如复用 v4 索引，在配置副本中将 `data.gni_clock` 设置为索引 JSON 顶层的原值，详见[数据说明](docs/DATA.md)。无需修改 H5 或索引。

使用 Python 3.10 或更高版本，正式训练默认要求支持 BF16 的 CUDA 设备。已有启动环境时，可先在项目父目录执行以下命令。也可以直接把 `EMG_WORK` 设为 CSV 和 JSON 所在目录的绝对路径。

```bash
source pose_study_work/run_env.sh
export EMG_WORK="$(cd "${WORK:-pose_study_work}" && pwd -P)"
cd v5
```

如旧环境中没有这些包，先安装与本机 CUDA 驱动匹配的 PyTorch，再执行 `python -m pip install -r requirements-train.txt`。下列命令在 v5 内执行。`PY` 可以是已有环境的 Python 路径。假设分配的是 1、3、5、7 号卡，按实际编号替换。若调度器已指定可见卡，保留原变量。

```bash
export CUDA_VISIBLE_DEVICES=1,3,5,7
PY="${PY:-python}"
N="$("$PY" -c 'import torch; print(torch.cuda.device_count())')"
"$PY" -c 'import torch, lightning, hydra; print(torch.__version__, torch.version.cuda, torch.cuda.device_count(), torch.cuda.is_bf16_supported())'
test "$N" -ge 1 || { echo '未检测到 CUDA 设备'; exit 1; }
cp -n configs/previous_server.yaml study.waveform.yaml
CFG=study.waveform.yaml
"$PY" run_pipeline.py --config "$CFG" --devices "$N" --plan
"$PY" run_pipeline.py --config "$CFG" --devices "$N" --check-data
```

如果 H5 根目录或文件名不同，先编辑新复制的 `study.waveform.yaml`。`cp -n` 会保留已有文件。请使用新版模板，旧版配置可能仍指定 spectral 作为主输入。

- `--plan` 不训练、不读取数据、不写作业，打印有效批量、各标注档学习率、更新步数和每项作业路径。
- `--check-data` 在 CPU 上检查索引、H5 头、每个来源的信号样例、B+C=D 窗口数、标注预算、泛化覆盖以及测试窗指纹。测试部分只核对几何和覆盖信息。它不会遍历所有信号值。原始数据模式需要先生成 CSV 及索引。
- `--devices N` 支持单机 1–8 卡。1、2、4、8 卡有效全局批量为 256，3、6、7 卡为 252，5 卡为 250。参数同时调整每卡样本数、梯度累积次数和监督阶段的批次数，尽量保持验证间隔。严谨跨版本对照优先选 1、2、4、8 卡并核对旧日志。若自行设置批量和累积，不传 `--devices`，模板默认为 4 × 16 × 4。
- 有效批量不同会改变每轮 SSL 更新数。恢复同一实验时始终使用相同卡数和配置。训练采用单个 Python 协调进程，由 Lightning 在可见卡上启动工作进程。不要再用 `torchrun` 或同时启动多个协调进程。
- 多卡训练时，数据加载进程使用 `spawn`，避免在 NCCL 初始化后再派生进程时继承通信状态。默认每卡每个加载器有 4 个工作进程。若主机内存或 `/dev/shm` 紧张，可在配置副本中调低 `training.data.num_workers`，设为 0 时由训练进程直接读数据。
- 本次修订更新了数据加载代码，作业会校验代码指纹。如果旧版已经启动过实验，请用原版续跑，或为新版指定新的 `--output`，保留旧结果。

### 全量训练与评估

上面的检查通过后，在同一终端执行。默认输出到 `$EMG_WORK/results-emg2pose-v5-waveform-r2`。

```bash
"$PY" run_pipeline.py --config "$CFG" --devices "$N"
```

默认三种子、两档标注共 **18 个预训练作业、90 个监督作业、90 个测试作业**，按顺序执行。每个种子含 6 个 SSL 权重，每档标注含 14 个波形条件和 1 个频谱 A。正式测试前统一冻结验证权重与计划。若尚未确定配方，先运行下一节的验证实验。

同一命令可以重复启动。完成的作业按身份与文件哈希复用，完整遍历 SSL 从已确认的轮次边界恢复。v5 中断的监督作业会保留原目录备份，再按相同种子从原始初始化重跑该作业。不同实验使用独立输出，切勿删除历史结果消除冲突。

## 2　先验证，再决定是否投入完整训练

### 对齐纯监督基线

两条命令分别复核 20k 步、3×10⁻⁴ 和 40k 步、1×10⁻⁴ 的配方。均关闭电极移位，使用全标注和绝对角监督，分别训练波形 A 和频谱 A。两套预设分别在主输出名后追加 `-baseline` 和 `-baseline-long`。

```bash
"$PY" run_pipeline.py --config "$CFG" --devices "$N" --preset baseline --validation-only
"$PY" run_pipeline.py --config "$CFG" --devices "$N" --preset baseline-long --validation-only
```

两种验证指标各保存一份最佳权重。比较 `reports/validation.md` 里的元素加权和用户等权结果。默认正式测试仍按用户等权选权重。此处只复核监督配方，历史 v2 的 14.80° 需要同样的评估窗口和计权方式才有可比性。

### 用原版 v4 编码器直接微调

`V4` 应指向旧流水线输出根目录，包含 `jobs/full-3ep/waveform/wide100/{B,C,D}/seed-*/ssl` 和流水线完成记录。请只加载可信的本地检查点。旧结果只有报告或单独导出的模型参数时，不能使用该批量复用入口。

```bash
V4="$EMG_WORK/results-emg2pose-v4"
"$PY" run_pipeline.py --config "$CFG" --devices "$N" --preset v4-delta --reuse-ssl "$V4" --check-data
"$PY" run_pipeline.py --config "$CFG" --devices "$N" --preset v4-delta --reuse-ssl "$V4" --validation-only
```

这一预设读取 v4 不带移位的 F0 权重，微调启用移位，比较 G0 和 G1，并加入同样监督设置的频谱 A。三种子两档标注共检查 9 个 SSL 作业，新增 54 个监督作业，输出名追加 `-v4-delta`。预训练数据索引、来源、目标、掩码、主干、种子、轮数、移位概率和文件完整性都需匹配。缺失或不匹配会报错，不会静默重训。v4 权重不能代替 F1 或启用了预训练移位的权重。

### 只训练与验证

```bash
"$PY" run_pipeline.py --config "$CFG" --devices "$N" --validation-only
```

只写验证结果和冻结计划，不启动测试。确定方案后用相同参数去掉 `--validation-only`，复核已完成作业后再执行测试。改变超参数、实验范围或数据需追加 `--output "$EMG_WORK/新的目录名"`。可用 `--reuse-ssl` 指向完成过相同 SSL 的旧目录，减少重复工作。额外的训练内开发集仅接受验证模式，禁止直接评估官方测试集。

## 3　配置与研究流程

| 组别 | 自监督语料 | 下游 |
|---|---|---|
| A | 无，随机初始化 | emg2pose 监督训练 |
| B | emg2pose 训练肌电 | emg2pose 微调 |
| C | 打字、手势、手写和腕角的训练肌电 | emg2pose 微调 |
| D | B 和 C 的训练肌电 | emg2pose 微调 |

F0 做 `wide100` 频谱功率和 RMS 遮掩重建，F1 额外预测 20 / 100 ms 包络变化，权重 0.25。G0 监督绝对角，G1 在同一预测轨迹上再监督 20 / 100 ms 有符号角增量，权重 0.5。A 没有预训练。每个训练窗口左移一格、原位、右移一格的概率分别为 25%、50%、25%，整窗偏移一致，验证与推理不移位。F 和 G 均不增加推理参数。

| `study.motion_study` | 默认三种子和两档标注下的用途 |
|---|---|
| `factorial` | 完整四条件，18 次 SSL、90 次监督 |
| `joint` | 仅联合方案和匹配监督组，9 次 SSL、30 次监督 |
| `delta` | 仅 F0 比较 G0 与 G1，9 次 SSL、54 次监督 |
| `supervised` | 仅两种 A、G0，无 SSL，12 次监督 |

上述数量包含 `spectral_control: true`。如改用 `frontends: [spectral]` 做整套频谱实验，同时设 `spectral_control: false` 并使用新输出目录。主流程的外部池为 `[1.0]`，`fixed_compute: false`、`optimize: false`、`tune_steps_lrs: []`。只做小规模验证时可改为 `seeds: [0]` 和 `label_fractions: [1.0]`，完整四条件为 6 次 SSL、15 次监督。只研究低标注也支持 `label_fractions: [0.1]`。

**低标注调度**　全标注默认 20k 步，预热 1,000 步，编码器和解码头均为 3×10⁻⁴。小于 100% 的档位默认采用 4k 步、预热 200 步，每 125 个优化器更新验证一次，头部 3×10⁻⁴，编码器 1×10⁻⁴。同档所有组共享该设置。数值为待验证起点。`low_label_schedule: {}` 可恢复相同监督时间表。

**标签抽样**　`training.data.label_policy: sessions` 选完整会话。`per_user` 在每名合格用户内选整段录制，保留同步双腕。`label_seed: 0` 固定监督子集，`null` 恢复跟随训练种子。不同标注比例所涵盖的实际时长与用户数见数据检查输出。详见[实验清单](docs/V5_EXPERIMENTS.md)。

## 4　结果与复现文件

| 文件 | 用途 |
|---|---|
| `reports/index.md` | 正式测试完成后的报告入口 |
| `reports/validation.md` | 验证结果，包含权重选择信息 |
| `reports/performance.md` | 各预算的绝对角、分人群、偏差与动态误差，以及相对频谱纯监督 A 的逐种子差异 |
| `reports/motion-effects-labels-*.md` | factorial 模式下的 F、G 独立贡献与交互 |
| `reports/*-paired-labels-*.md` | 相同条件下 A/B/C/D 的配对收益和区间 |
| `reports/frozen_recipe.json` | 测试前冻结的种子、配置、权重哈希和验证选择 |
| 监督作业目录下的 `validation_curve.jsonl` | 每次正式验证的曲线、按泛化场景统计和误差诊断 |
| 作业目录下的 `protocol.json`、`fit_summary.json` | 数据覆盖、标注指纹、训练预算、最优权重和资源开销 |

非原服务器路径请复制 `configs/v5.yaml` 后编辑 `output` 和 `data`。支持五种原始数据、已转 H5 配官方划分文件，或已有 CSV 与冻结索引。详见[转换指南](docs/DATA.md)。路径相对配置文件解析。`--output`、`--dev-index`、`--reuse-ssl` 的路径相对启动目录解析。

## 复用五源编码器

以下代码在 v5 目录运行，使用默认原服务器配置，从 F1 条件的 D 组 SSL 权重提取编码器，不含下游解码器。模型接收按冻结训练 RMS 缩放的单腕数据，内部按保存的前端配置处理波形。

```python
from pathlib import Path
import os
import json
import h5py
import torch
from semg_fm.pose_transfer.model import TransferEncoder

out = Path(os.environ["EMG_WORK"]) / "results-emg2pose-v5-waveform-r2"
recipe = json.loads((out / "reports/frozen_recipe.json").read_text(encoding="utf8"))
study = recipe["study"]
root = out / "jobs" / f"full-{study['ssl_epochs']}ep"
root = root / study["frontends"][0]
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
python -m pytest -q tests/test_rotation.py tests/test_roll_training.py tests/test_rotation_contract.py tests/test_v5_study.py tests/test_v5_contract.py tests/test_motion_ssl.py tests/test_pose_loss.py tests/test_v5_runtime.py
python tests/check_v5_gloo.py
python -m pytest -q
```

第一条在合成数据上验证训练、评估、断点契约、配对、因果性和混合精度。第二条使用本机双进程 CPU Gloo 比对分布式与单进程合批梯度。第三条还覆盖历史回归测试。CUDA BF16 测试和官方手模型测试需要相应设备及 `EMG2POSE_OFFICIAL_ROOT` 指向官方仓库。这些检查不提供真实完整测试集上的精度结论。

原波形主线用合成五源 H5 验证了三种子、两档标注的完整计划，18 次预训练、90 次微调和 90 次测试均能完成，同一命令再次启动时复用全部 198 项作业。该检查使用小模型、300 ms 窗、预训练 1 轮、每次监督 2 步，用于检查流程。另用本地真实五源 15 条记录子集验证了默认模型下损失与梯度有限，未执行优化器更新。A100 显存、运行时间和精度均需在目标机器上验证。
