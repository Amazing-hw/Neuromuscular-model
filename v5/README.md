# v5 · 从腕部肌电预训练到 20 关节角回归

**研究问题**　在不提供真实初始姿态的 emg2pose 测试中，预测肌电活动的变化能否提高编码器的跨任务迁移能力？给同一条预测轨迹同时施加绝对角和角增量监督，能否进一步降低绝对角 MAE？

[方法、公式与原论文核对](docs/V5_METHOD.md) · [五源数据与转换](docs/DATA.md) · [原服务器配置](configs/previous_server.yaml) · [通用配置](configs/v5.yaml)

## 先看实验设计

沿用 v4 的单腕 16 通道、2 kHz、`spectral` 前端、因果 Transformer 和单向 GRU。直接输出绝对角，每 20 ms 更新一次，5 秒窗独立起始。真实初姿、未来 EMG、历史真值均不作为推理输入。所有组的下游架构完全一致。默认方案有两个可以独立检验的因素。

| 因素 | 关闭 | 开启 |
|---|---|---|
| F，预训练 | `wide100` 遮掩重建 | 保留重建，加 0.25 倍的 20 / 100 ms 肌电包络变化预测损失 |
| G，监督训练 | 有效采样点的绝对角 MAE | 保留绝对角，加 0.5 倍的 20 / 100 ms 角增量 MAE 均值 |

F 只在预训练增加两个线性预测头，共 8,224 个参数，迁移时丢弃。G 比较同一条轨迹的有符号差分与真实差分，不增加推理参数。F1G1 表示二者都开启，F0G0 是使用同样移位增强的频谱基线。0.25 和 0.5 是实验起点，当前没有真实完整训练支持它们最优。

| 组别 | 自监督预训练语料 | 下游 |
|---|---|---|
| A | 随机初始化 | 仅用 emg2pose 标注监督训练 |
| B | emg2pose 训练集 EMG | emg2pose 微调 |
| C | 打字、离散手势、手写、腕角的训练 EMG | emg2pose 微调 |
| D | B 和 C 的全部训练 EMG | emg2pose 微调 |

默认 `motion_study: factorial`。B、C、D 各有 F0G0、F0G1、F1G0、F1G1 四种条件，A 只有 G0 和 G1。每个种子有 6 个预训练任务，每档标注有 14 个下游模型。两种微调损失及两档标注共享对应的同一份 SSL 权重。完整遍历每个来源的合格训练窗，不按来源等量抽样。监督阶段各组使用相同训练步数上限。

## 左右一格的电极移位增强

[原服务器配置](configs/previous_server.yaml) 和 [通用配置](configs/v5.yaml) 默认在预训练和下游监督训练中开启。每个单腕窗口独立抽一次，左移一格 25%，原位 50%，右移一格 25%。循环移位只作用于 16 个电极的通道轴。整个窗口共用同一个偏移，原始 H5、姿态标签、手侧和时间戳不变。验证、测试与常规推理保持原始通道顺序，不增加推理次数。

**已有服务器配置的迁移**　旧的 `study.local.yaml` 缺少这两个字段时，两阶段默认均为零，以便复核历史配置。沿用旧文件时保留数据路径、批量和卡数，仅更新顶层 `output` 并将下列两项并入已有的 `study`，避免重复定义 `study`。也可以复制新版模板到一个新文件。

```yaml
output: ${EMG_WORK}/results-emg2pose-v5-roll1
study:
  ssl_roll_probability: 0.5
  pose_roll_probability: 0.5
```

每个参数是发生移位的总概率 `p`，取值 0 到 1，左右各 `p/2`。所有监督组 A/B/C/D 都使用相同的 `pose_roll_probability`，所有自监督组 B/C/D 都使用相同的 `ssl_roll_probability`。`--plan`和 `--check-data` 的 `train_roll_probability` 会显示实际设置。

| 对照 | 预训练 | 监督训练 | 目的 |
|---|---:|---:|---|
| R0 | 0.0 | 0.0 | 关闭增强，复核无移位设置 |
| R1 | 0.0 | 0.5 | 检验只在监督阶段增强的效果 |
| R2（默认） | 0.5 | 0.5 | 在 R1 基础上检验预训练增强的额外效果 |

对照使用各自的输出目录。设置为 1.0 时左右各半，所有训练窗都移位。用 `pose_transfer.py` 单独启动时这两个参数位于 Hydra 顶层，默认为零。加载预训练权重微调时，`ssl_roll_probability` 应与该权重的训练设置相同。旧版无移位字段的权重按 0.0 处理，可做 R1 初始化。R2 需要启用移位重新预训练。详见[方法说明](docs/V5_METHOD.md)。

## 在原服务器运行

已有 canonical H5、官方 CSV、冻结 JSON 时无需重新转换。版本号 v5 指代码，索引可继续使用 v3 或校验匹配的 v4。原有环境已激活时，只需把 `EMG_WORK` 指向 CSV 和 JSON 所在的绝对目录。也可以从原来能找到 `pose_study_work/run_env.sh` 的位置运行下列命令。

```bash
source pose_study_work/run_env.sh
export EMG_WORK="$(cd "${WORK:-pose_study_work}" && pwd -P)"
cd /path/to/v5
export CUDA_VISIBLE_DEVICES=1,3,6
cp -n configs/previous_server.yaml study.local.yaml
"${PY:-python}" -c "import torch, lightning, hydra; print(torch.__version__, torch.version.cuda, torch.cuda.device_count(), torch.cuda.is_bf16_supported())"
```

复制配置只做一次。根据机器修改 `study.local.yaml`。模板默认 H5 为 `/media/SSD6/personal/emgfmdata`，读取 `$EMG_WORK/splits.release.v3.csv` 和 `$EMG_WORK/pose_transfer_release.v3.json`，新写入 `$EMG_WORK/results-emg2pose-v5-roll1`。模板用单机 3 卡、每卡 16 窗、累积 4 次、BF16 混合精度，名义全局批量为 192。按实际分配修改 `training.trainer.devices` 与可见卡。单卡可设 `CUDA_VISIBLE_DEVICES=5` 和 `devices: 1`。由调度器分配 GPU 时沿用已有可见卡设置。

```bash
"${PY:-python}" run_pipeline.py --config study.local.yaml --plan
"${PY:-python}" run_pipeline.py --config study.local.yaml --check-data
```

- `--plan` 不读训练数据、不写作业。默认应列出 **18 个预训练、84 个监督训练、84 个测试和 10 份比较报告**。各项依次执行，每项使用已分配的全部卡。
- `--check-data` 在 CPU 上核对已有清单、冻结索引、窗口覆盖和 B+C=D。每个来源抽取训练样例，检查输入、重建目标、包络变化目标有限性。检查训练和验证样例在每个时间尺度的有效角配对数。测试只查覆盖和窗口指纹，不算测试误差。该检查没有逐样本扫描全部数据。
- 默认 1 秒 SSL 窗生成 `[50,16,40]` 的输入、`[10,16,9]` 的重建目标。对照历史完整索引时，原数据记录总数为 28,612，测试集 6,167 条记录、69,573 个 5 秒窗口、178 名用户、678 个会话。仅对同一份历史划分与过滤规则使用这些参考值。

确认路径和卡数后，从同一环境启动一次。单节点只运行一个协调进程，Lightning 会负责派生工作进程，外层勿再套多进程 `torchrun`。

```bash
"${PY:-python}" run_pipeline.py --config study.local.yaml
```

中断后执行同一条命令。任务会核对数据、代码、配置及已完成产物摘要。全遍历 SSL 从已核验的完整轮次恢复。为避免多进程预取改变配对采样，未完成的微调归档到 `interrupted/`，从原初始化和种子重跑该项。已完成的其他任务会复用。改变代码、训练配置、卡数或研究范围时换一个新 `output`。

## 按算力选择研究范围

| 配置项 | 设置和用途 |
|---|---|
| `motion_study: factorial` | 推荐用于研究。若先做全标注单种子试验，改为 `seeds: [0]` 和 `label_fractions: [1.0]`，共 6 次 SSL、14 次监督和 14 次评估 |
| `motion_study: joint` | 只运行联合方案与匹配的 A/B/C/D。默认三个种子和两档标注时共 9 次 SSL、24 次监督和 24 次评估，不能拆分两个因素的贡献 |
| `horizons: [1, 5]` | 步长单位为 20 ms。仅保留 `[1]` 或 `[5]` 可单独检验一个尺度。两类辅助目标共享这组时距 |
| `motion_weight: 0.25`、`delta_weight: 0.5` | 开启时的正权重。关闭对照由 factorial 自动生成。调权只用验证集并另存配置和输出 |
| `seeds: [0, 1, 2]`、`label_fractions: [1.0, 0.1]` | 按种子配对，10% 预算按训练会话选取，完整验证和测试集保持相同 |
| `ssl_epochs: 3`、`pose_steps: 20000` | 每个入选的 SSL 窗每轮遍历一次。监督训练从 emg2pose 训练池采样，按用户等权验证 MAE 选最佳检查点 |

v5 固定一个前端、`wide100`、全量外部池和完整遍历。请保留 `optimize: false`、`fixed_compute: false`、`tune_steps_lrs: []`。可单独将 `frontends` 改为 `[waveform]`，用新目录重复研究。若需 v4 的多前端矩阵，请用 [旧版对照模板](configs/v4_previous_server.yaml) 并另设输出目录。默认预训练窗 1 秒、步长 0.5 秒，监督与评估窗 5 秒。预算有限时优先减少标注档数，保留配对种子与完整消融。

## 从哪里读结果

首先打开 `$EMG_WORK/results-emg2pose-v5-roll1/reports/index.md`。对每个模型按验证用户等权 MAE 选择最佳检查点，再对同一组、同一标签比例的候选方案计算跨种子平均验证 MAE。选取最低者，完全相同时优先辅助项较少者，再按 F、G 的顺序决胜。测试开始之前，将选择、检查点哈希及全部预设测试写入 `frozen_recipe.json`。索引链接各个种子的权重。组内最优模型用于选型，关于数据来源的推断应看固定相同 F、G 条件下的对照。

| 报告 | 研究问题 |
|---|---|
| `motion-effects-labels-1.md` | 全标注下的 14 组模型。看绝对角和角增量 MAE，再看每个因素的配对收益、交互项、用户与种子区间 |
| `motion-effects-labels-0.1.md` | 训练标签减少时，预训练是否更有价值 |
| `wide100-angle-paired-labels-1.md`、`wide100-joint-paired-labels-1.md` | 固定原重建目标，比较绝对角监督和联合监督 |
| `motion100-angle-paired-labels-1.md`、`motion100-joint-paired-labels-1.md` | 固定新预训练目标，分别检查两个监督条件下的各组误差、预算和泛化子组 |

先确认 D 的绝对角 MAE 是否下降，再看 `B-D` 和 `A-C`。正数表示减号右侧误差更低。若 B 退化，也会让 `B-D` 看起来变大。仅增量误差降低时，结论限于动作变化跟踪更准确。完整遍历时 D 的训练更新比 B 更多，应同时报告数据量和更新数。按用户和按种子重采样是两个不同视角，三种子的区间不宜过度解读。若要逐窗导出后计算官方正向运动学指标，请见 [landmark 指南](docs/POSE_LANDMARKS.md)。

## 新环境或新数据

使用 Python 3.10+ 和与服务器驱动匹配的 CUDA 版 PyTorch。在 v5 目录中安装依赖并复制路径模板。

```bash
python -m pip install -r requirements-train.txt
cp -n configs/v5.yaml study.local.yaml
```

根据[数据指南](docs/DATA.md)替换 `output`、`data`，保留模板的 `study` 与 `training`。可从五种原始格式、已有 canonical H5 与官方划分参考文件、或已有 CSV 与索引启动。若还需生成索引，先使用 `--plan` 再正式运行，入口会自动准备数据。`--check-data` 需要清单与索引已经落盘。路径相对于所用 YAML 解析。只做格式转换时可单独安装 `requirements.txt`。

## 复用五源编码器

以下代码在 v5 目录运行，使用默认原服务器配置，从 F1 条件的 D 组 SSL 权重提取编码器，不含下游解码器。模型接收按冻结训练 RMS 缩放的单腕数据，内部完成相同的频谱计算。

```python
from pathlib import Path
import os
import json
import h5py
import torch
from semg_fm.pose_transfer.model import TransferEncoder

out = Path(os.environ["EMG_WORK"]) / "results-emg2pose-v5-roll1"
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

### 左右一格增强版核验记录

本地使用 Windows、Python 3.13.5、PyTorch 2.14.0、Lightning 2.6.5、Hydra 1.3.2。版本用于说明复核环境。服务器可继续使用符合依赖要求且与本机 CUDA 驱动匹配的环境。

- 全部回归测试中 481 项通过，4 项因无 CUDA 设备跳过。双进程 CPU Gloo 对比四种场景，损失最大差为 `1.49e-8`，梯度最大差为 `7.45e-9`。
- 以默认总概率 0.5 复核 32,768 个合成窗口。左移 8,253 个，原位 16,353 个，右移 8,162 个。覆盖单窗全时段一致、频谱和包络目标同步、验证与测试不移位、预训练完整轮次恢复和配对检查。
- 合成五源 H5 按 3 个种子、2 档标签、完整条件组合跑通 18 个预训练、84 个监督、84 个测试和 10 份配对报告。使用小模型、300 ms 窗、1 轮 SSL 和 2 步监督，只检验流程。
- 本地 15 条真实记录子集通过读取检查。B、C、D 分别有 316、7,263、7,579 个预训练窗。抽取五源训练样例和一个 5 秒姿态训练窗，验证默认模型维度下的损失及梯度有限，未做优化器更新。
- 尚未执行 A100 多卡训练或完整真实测试集评估。最终精度、运行耗时和显存峰值需要在目标服务器上测量。
