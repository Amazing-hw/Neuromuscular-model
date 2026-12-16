# 波形基线的可选电极邻接消融

研究问题是，在同一预训练来源、训练预算和因果解码流程下，沿腕带通道顺序共享局部滤波器，能否降低对未见用户的手部姿态误差。下文沿用旧目标选型实验的输出目录，指向 `configs/pipeline.yaml` 对应的单输入研究。v4 主实验的互谱近邻关系在 `mpf.py` 内计算。

emg2pose 的腕带沿腕周排列 16 对差分电极。通道 0 与 15 之间有尺侧间隙，宽度随腕围和松紧变化。下文的近邻按采集通道索引定义，0 与 15 的循环连接是模型近似。该假设依赖输入保留采集顺序。[emg2pose，附录 B.1](https://papers.neurips.cc/paper_files/paper/2024/file/64f8884f6ba3d9ace5bb647c4f917896-Paper-Datasets_and_Benchmarks_Track.pdf)

| 几何配置 | 通道 i 在混合支路读取的索引（模 16） | 支路参数量 | 单阶段 Hydra 配置 |
|---|---|---:|---|
| none，已发布的默认编码器 | 关闭支路 | 0 | `model.ring_mixing=false` |
| local，已有近邻支路 | i−1、i、i+1 | 4 × channel_dim | `model.ring_mixing=true` |
| distant，远邻对照 | i−7、i、i+7 | 4 × channel_dim | `model.ring_mixing=true +model.ring_stride=7` |

每个特征维度在同一时间 patch 内读取三路输入，经过带偏置的一维深度卷积和 GELU 后，与输入残差相加。16 个电极共享滤波系数，通道身份嵌入和按原始顺序拼接的读出保留电极位置。两种步长均形成有 16 个节点的连通环。每个输出位置两侧各有一个不同的邻居。步长 7 让两个输入都远离中心电极，同时保留近邻组的卷积参数形状、连接数、乘加次数和时间延迟。取默认 `channel_dim=16` 时，支路有 64 个可训练参数。

## 配对与判读

1. 先固定 C 的外部训练池及其验证入选的频谱目标，以相同 seed、掩码策略、标签比例、训练步数和验证选择规则运行 local 与 distant。从预训练开始各自使用同一拓扑，保存独立的 SSL 与微调权重。none 提供增加整个残差支路的参照。
2. 用 `python compare_pose_transfer.py --geometry-ablation LOCAL_RESULTS DISTANT_RESULTS --output geometry.md` 比较同一实验组与标签比例的两侧结果。`LOCAL_RESULTS` 与 `DISTANT_RESULTS` 可以是评估 JSON 或仅包含该实验组和标签比例的目录。两侧须有相同的完整 seed 集。报告给出逐 seed 的近邻收益（远邻 MAE 减近邻 MAE）、用户等权收益及按用户配对重采样的区间。归因到几何时主要看 local 与 distant 的差值。local 相对 none 的差值还包含引入卷积分支的整体效应。
3. 若 C 上出现可重复的近邻收益，在 D（多源预训练）复现同一对照，再于固定拓扑下比较 D 与 B。按固定总更新步数比较 D 与 B，可以检验同一更新预算下更换数据池的效果。若两组按相同全量轮数训练，需同时报告真实窗口数和实际更新步数，此时差值同时反映数据来源与额外训练量。若两种拓扑都胜过 none 且彼此接近，结果支持混合支路，几何特异性仍待证实。
4. 含连续电极弧段的掩码会改变两种拓扑接触可见邻道的机会。以测试集姿态 MAE 判断迁移效果，并结合逐用户和泛化子组结果解释。如需分析这一机制，可在相同来源和预算下使用已有纯时间掩码复核。

## 用 C 的冻结目标运行几何对照

以下 Bash 示例对应 `configs/previous_server.yaml` 的默认三卡、三轮和种子 0/1/2。先运行 README 的端到端流程，并在同一激活环境中保留 `EMG_WORK`。如改过原运行的设备、批量、外部子集种子、路径或轮数，相应更新本例。两个几何组共享默认的监督配方与直接读出。

```bash
RESULT="$EMG_WORK/results-emg2pose-spectrum"
OBJECTIVE=$(python -c 'import json,sys; print(json.load(open(sys.argv[1]))["method"]["objective"])' "$RESULT/reports/frozen_recipe.json")
GEO="$EMG_WORK/geometry-C-spectrum"
GARGS=(--data-root /media/SSD6/personal/emgfmdata
       --manifest "$EMG_WORK/splits.release.v3.csv" --prepared "$EMG_WORK/pose_transfer_release.v3.json"
       --output "$GEO" --devices 3 --batch-per-gpu 16 --accumulate 4 --seeds 0 1 2
       --arms C --protocol full-pass --ssl-epochs 3 --ssl-objective "$OBJECTIVE"
       --validation-monitor val/subject_macro_mae_deg)
for stage in pretrain finetune evaluate; do
  for topology in local distant; do
    python run_pose_study.py "${GARGS[@]}" --geometry "$topology" --stage "$stage"
  done
done
SUBDIR=
if [[ "$OBJECTIVE" != reconstruction ]]; then SUBDIR="/ssl-$OBJECTIVE"; fi
python compare_pose_transfer.py --geometry-ablation \
  "$GEO/full-pass-3ep"/geometry-{local,distant}"$SUBDIR"/validation-subject-macro/C/seed-*/test-1/evaluation.json \
  --output "$GEO/geometry-C.md"
```

比较报告中的配对收益是远邻 MAE 减近邻 MAE。合成测试覆盖边界电极影响范围、参数量、旧权重加载及时间掩码隔离；真实姿态误差由服务器实验测量。
