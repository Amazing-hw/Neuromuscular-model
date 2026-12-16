# 分阶段运行与历史配方复核

> 本文保留旧版独立作业说明。v5 联合损失与完整对照请用 [v5 运行指南](README.md) 和 [方法说明](docs/V5_METHOD.md)。

主比较为 **D 对 A** 和 **C 对 A**。C 仅在外部四源训练 EMG 上预训练，再以与其他组相同的 pose 标签微调。A 为随机初始化，D 使用五类训练 EMG，B 只使用 pose 训练 EMG。B 对 A 衡量同域预训练收益，D 对 B 检验在相同 pose 暴露轮数上加入外部数据的实用收益。D 的更新数和计算量随之增加。[研究设计](docs/RESEARCH.md)

v4 的波形与频谱配对实验从 [README](README.md) 的 `run_pipeline.py` 入口启动，原服务器模板固定 `wide100` 目标。下文是旧版分阶段命令，默认走波形输入。若通过 Hydra 独立启动频谱版，在预训练、微调及评估的 `pose_transfer.py` 命令中均追加 `+model.input_frontend=spectral`，并保持相同标签、目标和数据设置。各次研究使用独立输出目录。

## 环境与路径

以下示例在 Linux 服务器的项目目录执行。按实际挂载点设置路径。`ROOT` 下需要五源 canonical H5 及 `manifest.csv`。迁移 H5 时保留相对路径。在兼容的 CUDA/PyTorch 环境中安装训练依赖。仅预览计划可使用标准库。[H5 转换步骤](README.md) · [官方发布划分文件](docs/official_release_splits.md)

```bash
cd /work/Neuromuscular-model/v4
python -m pip install -r requirements-train.txt
ROOT=/data/emg/canonical
REF=/data/emg/split_refs
RAW_POSE_METADATA=/data/emg/raw/emg2pose_data/metadata.csv
WORK=/work/pose_study_work
OUT="$WORK/results"
mkdir -p "$WORK"
```

## 准备数据索引

```bash
python -m semg_fm.pose_transfer.official_splits \
  --manifest "$ROOT/manifest.csv" --pose-metadata "$RAW_POSE_METADATA" \
  --typing-config "$REF/generic.yaml" --gni-dir "$REF" \
  --output "$WORK/splits.release.v3.csv" --report "$WORK/split_discrepancies.json"

python pose_transfer.py action=prepare "data.root=$ROOT" \
  "data.manifest=$WORK/splits.release.v3.csv" \
  "data.prepared=$WORK/pose_transfer_release.v4.json" data.gni_clock=auto
```

先核对 `split_discrepancies.json` 中的来源匹配和缺失项。准备子集时可在划分命令上加 `--allow-subset` 并报告缺项。启动器要求官方划分、排除与验证或测试记录配对的 pose 训练侧腕，以及版本 3 或以上的 prepared 索引。所有配对实验共用同一索引。改变划分、时钟、数据或标签时，为新索引及结果使用单独路径。

新 prepare 生成 v4，根据原始时钟和起点裁剪官方区间，仅用最终训练区间估计各源 RMS。对分包 GNI，`auto` 校验 `/signal/sample_time_s` 和原始包的时间间隔。若旧 H5 仅保存原始包时钟，确认其包首戳和连续性后可在准备命令改用 `data.gni_clock=derive_nominal`。索引中的逐记录 `window_clock` 和逐源断点数可用于核对。重现历史服务器结果须沿用冻结的 v3 文件及哈希。[时钟选择与核验](docs/packet_clock.md)

## 全量三轮预训练

三张 GPU，每卡每批 16 窗，累积 4 批，完整更新对应 192 个窗口槽位。每轮把该组全部合格 SSL 窗口打乱后全局遍历一次，各卡分别读取，尾批补位权重为零。相邻训练窗允许重叠。“一轮”按唯一窗口起止下标计数。B 和 D 每轮各遍历全部 pose 窗口。D 还遍历四个外部源各自的全部窗口。监督训练按配置的更新上限和验证 MAE 选取权重。

```bash
export CUDA_VISIBLE_DEVICES=4,5,6
ARGS=(--data-root "$ROOT" --manifest "$WORK/splits.release.v3.csv"
      --prepared "$WORK/pose_transfer_release.v4.json" --output "$OUT"
      --devices 3 --batch-per-gpu 16 --accumulate 4 --seeds 0 1 2)
FULL=(--protocol full-pass --ssl-epochs 3)
STUDY="$OUT/full-pass-3ep"

# 默认仅打印计划
python run_pose_study.py "${ARGS[@]}" "${FULL[@]}" --arms A B C D

python run_pose_study.py "${ARGS[@]}" "${FULL[@]}" --arms A B C D --stage pretrain
python run_pose_study.py "${ARGS[@]}" "${FULL[@]}" --arms A B C D --stage finetune
python run_pose_study.py "${ARGS[@]}" "${FULL[@]}" --arms A B C D --stage evaluate
python compare_pose_transfer.py "$STUDY"/{A,B,C,D}/seed-*/test-1/evaluation.json \
  --output "$STUDY/comparison.md"
```

| 组 | 权重初始化 | 全量协议 SSL | 默认姿态监督更新上限 |
| --- | --- | --- | ---: |
| A | 随机 | 无 | 20,000 |
| B | pose SSL | pose 训练窗 × 3 轮 | 20,000 |
| D | 五源 SSL | 五源训练窗 × 3 轮 | 20,000 |
| C | 外部 SSL | 外部四源训练窗 × 3 轮 | 20,000 |
| E | 随机 | 无 | 60,000 |

可用 `--arms` 和 `--seeds` 选择组合。每组每个种子的结果在 `$STUDY/<组>/seed-<种子>/`。其中 `ssl/` 保存预训练，`pose-1/` 保存全标签微调，`test-1/` 保存从最佳验证 checkpoint 得到的测试结果。预训练完成后核对 `fit_summary.json` 的 `verified_epochs`、`real_window_presentations` 和实际更新数。各源的训练窗数见 `protocol.json`。训练耗时、GPU 小时和输入 token 数应与误差一起报告。

**历史固定步数协议**仍是省略 `--protocol` 时的默认行为，也可显式传 `--protocol fixed-steps`。B/C/D 各预训练 40,000 次更新，依源窗口数的平方根分配抽样概率，带放回抽样。该协议结果在 `$OUT/<组>/seed-<种子>/`。复用历史索引时将 `--prepared` 改为历史文件，并核对原运行的完整配置。E 默认的 60,000 步与默认固定步数 D 的总更新数相同。全量协议的 D 更新数取决于覆盖范围及批量。

中断后可先打印目标组和种子的计划，再为单阶段命令设置 `resume_from=.../checkpoints/last.ckpt`，移除 `init_encoder` 并沿用原运行配置和目录。全量预训练从已验证完整轮的检查点继续，轮中未完成的进度回到上个完整边界。新协议在每轮按运行种子、轮号与 rank 派生掩码及 dropout 的 Torch 随机流，数据加载器独立管理 worker 的随机种子。断点记录 `rng_policy=torch_epoch_rank_v1`。更换设备、精度或底层库时需要单独检验数值复现。

## 少标注、监督调参与电极几何

**少标注。** 先完成对应组和种子的 SSL，再对微调与测试传入同一比例。监督样本按采集会话取嵌套子集。以下两条命令自动复用 `ssl/`，写入 `pose-0.1/` 与 `test-0.1/`。1% 标注用 `0.01`。

```bash
python run_pose_study.py "${ARGS[@]}" "${FULL[@]}" --arms A B C D --stage finetune --label-fraction 0.1
python run_pose_study.py "${ARGS[@]}" "${FULL[@]}" --arms A B C D --stage evaluate --label-fraction 0.1
```

**监督调参。** 可给每组尝试多个 `--pose-steps` 和 `--pose-lr` 候选。两项只影响监督阶段。先规定候选及跨 seed 汇总规则，仅用完整验证集的 MAE 选学习率和更新上限。冻结各组选定方案后才运行 evaluate，向 finetune 和 evaluate 传相同的两项参数，保证测试读取相应的验证最佳权重。例如先运行以下候选的三个微调。若最终选中该配置，再执行第二条命令。

```bash
TUNE=(--arms D --pose-steps 30000 --pose-lr 0.0001)
python run_pose_study.py "${ARGS[@]}" "${FULL[@]}" "${TUNE[@]}" --stage finetune
python run_pose_study.py "${ARGS[@]}" "${FULL[@]}" "${TUNE[@]}" --stage evaluate
```

该例自动写入 `pose-1-s30000-lr0.0001/` 和 `test-1-s30000-lr0.0001/`，沿用同一个 `ssl/`。检查点和测试结果按候选分开保存。若最终 A、B、D 的监督配置一致，可用默认 `--supervised-budget matched` 汇总。若各组独立用验证集选择上限或学习率，比较时指定 `--supervised-budget validation-selected`，输入仅包含每组每个 seed 选定方案的 `evaluation.json`。比较表记录监督步数上限、学习率及实际评估 checkpoint 的步数。正式强基线使用验证选择流程冻结候选，再评估测试集。[验证集选择命令](docs/validation_selection.md)

**频谱和几何消融。** 单项训练可指定 `--ssl-objective wide100` 或 `--ssl-objective band100`；Hydra 单阶段对应 `objective.spectral_target=wide100` 或 `band100`。每端保持相同的窗口与训练协议。手动启动器缺省沿用历史元素加权验证；与新端到端结果对应时须在所有阶段加 `--validation-monitor val/subject_macro_mae_deg`。在 C 上复用验证入选目标并比较 local、distant 的完整命令见[电极邻接消融](docs/geometry_ablation.md)。以下是历史 patch/B 基线在默认监视器下的汇总示例，需先以 `--geometry local` 和 `--geometry distant` 各自执行 pretrain、finetune、evaluate。

```bash
python compare_pose_transfer.py --geometry-ablation \
  "$STUDY"/geometry-{local,distant}/B/seed-*/test-1/evaluation.json \
  --output "$STUDY/geometry-B.md"
```

## 读取结果

- 每次运行的 `resolved_config.yaml`、`protocol.json` 和 `run_metadata.json` 保存配置、训练条件、数据覆盖及代码摘要。微调结束后，`fit_summary.json` 记录验证 MAE 最佳权重文件名和 SHA256。保留其与 `checkpoints/` 的相对位置。
- `evaluation.json` 给出按有效角度元素计算的 MAE 和 RMSE（度），以及按用户和官方泛化场景汇总的结果。本地默认 SSL 用 1 秒窗、0.5 秒步长。监督训练和测试用 5 秒非重叠窗。各窗重置状态，40 样本 patch 末端开始预测。首 39 个样本、IK 失败和非有限标签不计分。
- `comparison.md` 中正收益表示方法降低了误差。优先读 `MAE(A) − MAE(D)`，再读 `MAE(B) − MAE(D)`。同时核对逐 seed 差值和用户等权区间。后者在已观察种子的条件下按用户配对重采样。历史 fixed-steps 结果与新 full-pass 结果各自汇总。
- 需要指尖和手部三维 landmark 距离时，在 evaluate 命令加 `--export-predictions`，给逐帧导出预留空间。[毫米误差评估](docs/POSE_LANDMARKS.md)

## CPU 自检

```bash
python -B -m pytest -q
python pose_transfer.py --cfg job data.root=/data/example
```

第一条命令运行本地测试，检查窗口覆盖、分包时钟、配对比较和几何邻接等行为。依赖 CUDA 的项目按环境执行或跳过。第二条打印 Hydra 解析后的配置。可设置 `EMG2POSE_OFFICIAL_ROOT` 指向官方 emg2pose 仓库，核验依赖手模型的数值。真实数据的姿态精度、GPU 显存和吞吐量以对应服务器运行记录为准。
