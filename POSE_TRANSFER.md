# 运行多源 EMG 到 emg2pose 的迁移实验

默认比较 A、B、D 三组。A 直接用姿态标注训练，B 先用 emg2pose 的训练 EMG 做自监督预训练，D 在同样的预训练预算下混入另外四类腕部 EMG。B 与 D 的配对差值回答外部语料能否降低关节角误差。[研究设计](docs/research/08_meta_pose_transfer.md)

## 环境与路径

以下为 Linux 服务器上的 Bash 命令。从项目根目录执行，按实际挂载点设置绝对路径。在兼容的 CUDA/PyTorch 环境中安装训练依赖。只预览计划时，启动器使用 Python 标准库。

```bash
cd /work/Neuromuscular-model
python -m pip install -r requirements-train.txt
ROOT=/data/emg/canonical
REF=/data/emg/split_refs
RAW_POSE_METADATA=/data/emg/raw/emg2pose_data/metadata.csv
OUT=/work/results/pose-study
```

`ROOT` 下应有五个转换器写出的 H5 和 `manifest.csv`。复制数据时保留 H5 相对根目录的层级。首次从原始数据开始见[五个独立转换命令](README.md)。取得 pose 元数据、键盘 generic 配置、三份 GNI corpus CSV 的方法见[官方划分说明](docs/official_release_splits.md)。

## 生成正式划分和数据索引

```bash
python -m semg_fm.pose_transfer.official_splits \
  --manifest "$ROOT/manifest.csv" --pose-metadata "$RAW_POSE_METADATA" \
  --typing-config "$REF/generic.yaml" --gni-dir "$REF" \
  --output "$ROOT/splits.release.v3.csv" --report "$ROOT/split_discrepancies.json"

python pose_transfer.py action=prepare "data.root=$ROOT" \
  "data.manifest=$ROOT/splits.release.v3.csv" "data.prepared=$ROOT/pose_transfer_release.v3.json"
```

先核对 `split_discrepancies.json`。默认要求完整发布数据。若确认研究仅覆盖可用子集，在生成划分时显式加 `--allow-subset` 并报告缺项。官方来源对齐、训练对侧腕排除规则和版本 3 或以上的 prepared 索引是正式启动器的要求。已有同版索引、划分和 H5 可共同复用。改变数据内容、分配或标签规则时，重新生成索引并另选实验输出目录。

`prepare` 统计各来源的时钟断点、官方区间内可用时长和 pose 有效帧，在最终训练池拟合各来源 RMS。与 pose 验证或测试记录配对的训练侧文件默认排除。D 组要求五类来源各自至少能形成一个完整训练窗。

## 预览和执行

以下示例使用四张 GPU，每卡每批 16 窗，累积两批，每次更新共 128 窗。按分配到的设备调整 `CUDA_VISIBLE_DEVICES`、`--devices` 和每卡批量。各实验组使用相同的训练设置。

```bash
export CUDA_VISIBLE_DEVICES=0,1,2,3
ARGS=(--data-root "$ROOT" --manifest "$ROOT/splits.release.v3.csv"
      --prepared "$ROOT/pose_transfer_release.v3.json" --output "$OUT"
      --devices 4 --batch-per-gpu 16 --accumulate 2)
python run_pose_study.py "${ARGS[@]}"
```

预览按默认种子 0、1、2 打印 6 条预训练、9 条微调和 9 条测试命令。初始标签比例为 100%。准备就绪后按顺序执行以下命令。需要毫米单位的指尖和手部 landmark 距离时，在执行 evaluate 的同一条命令末尾添加 `--export-predictions`，预留逐帧导出的磁盘空间。

```bash
python run_pose_study.py "${ARGS[@]}" --stage pretrain
python run_pose_study.py "${ARGS[@]}" --stage finetune
python run_pose_study.py "${ARGS[@]}" --stage evaluate
python compare_pose_transfer.py "$OUT" --output "$OUT/comparison.md"
```

| 组 | 自监督预训练来源 | 预训练更新 | pose 监督更新 |
|---|---|---:|---:|
| A | 随机初始化 | 0 | 20,000 |
| B | 仅 emg2pose | 40,000 | 20,000 |
| D | 全部五类 | 40,000 | 20,000 |
| C | 仅其他四类 | 40,000 | 20,000 |
| E | 随机初始化 | 0 | 60,000 |

补充 C/E 时加 `--arms C E`。低标签实验在微调与评估命令同时加 `--label-fraction 0.1` 或 `0.01`，同一组和种子复用预训练结果。按原始会话取嵌套标签子集。中断后可用 `--arms` 和 `--seeds` 选择剩余组合。要续训某次未完成的运行，可在其预览出的单阶段命令加入 `resume_from=.../checkpoints/last.ckpt`，并删除 `init_encoder` 参数，沿用原始输出目录和训练配置。epoch 中途续训可能改变后续取样顺序。

## 核对结果

每组每个种子对应 `$OUT/<组>/seed-<种子>/`。其中 `ssl/` 保存预训练，`pose-1/` 保存全标签微调，`test-1/` 保存评估。低标签目录以实际比例结尾。

- 运行目录中的 `resolved_config.yaml`、`protocol.json`、`run_metadata.json` 记录实际配置、数据覆盖、代码与配置摘要。微调目录的 `fit_summary.json` 记录完成步数、验证 MAE 最佳权重与哈希，保留其与 `checkpoints/` 的相对位置。
- `evaluation.json` 给出有效角度数、MAE 和 RMSE（度），以及按用户和官方泛化场景聚合的指标。监督训练与测试默认使用 5 秒非重叠窗，每窗重置状态，每个 40 样本 patch 末端产生预测。首 39 个样本、IK 失败和非有限标签不计分。
- `comparison.md` 报告配对种子上的 `MAE(B) − MAE(D)`。正值表示该种子下 D 组误差更低。并列核对逐种子差值、用户等权区间、留出用户场景及低标签结果。E 组匹配总更新数，计算成本还需记录 GPU 小时与输入 token 数。
- 已导出预测时，可以用官方手模型计算毫米误差。[空间误差评估](docs/POSE_LANDMARKS.md)

## 本地自检

```bash
python -B -m pytest -q
python pose_transfer.py --cfg job data.root=/data/example
```

本次精简版独立测试通过 163 项，1 项 CUDA 测试跳过。使用上一版人工数据和权重复核时，1,629 个有效角度的 MAE 与 RMSE 均与参考值一致。

可设置 `EMG2POSE_OFFICIAL_ROOT` 指向已取得的官方 emg2pose 代码根目录，以运行依赖官方手模型的数值核验。真实性能、显存和吞吐量以相应服务器的数据与训练记录为准。
