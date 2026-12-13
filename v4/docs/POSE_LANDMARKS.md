# emg2pose 手部 landmark 与指尖误差

在运行指南的 Bash 示例中，首次执行测试阶段时加 `--export-predictions`。启动器会在各组的评估目录写出 `evaluation.json` 和 `predictions/rank-*/batch-*.npz`。下例评估 D 组 seed 0 的全标签结果。[姿态迁移运行指南](../POSE_TRANSFER.md)

```bash
python run_pose_study.py "${ARGS[@]}" --stage evaluate --export-predictions
python evaluate_pose_landmarks.py "$OUT/D/seed-0/test-1" --official-root /path/to/emg2pose --device cpu
```

将 `--official-root` 替换为固定版本的官方 emg2pose 代码根目录。若已安装含默认手模型的官方包，可省略此参数。支持 `--device cuda:0`。工具调用官方 `LandmarkDistances` 和默认 UmeTrack 手模型，将原顺序的 20 维关节角从弧度映射到手部空间坐标。[官方实现](https://github.com/facebookresearch/emg2pose/blob/main/emg2pose/metrics.py)

输出写入同一评估目录的 `landmark_evaluation.json`。每窗从首帧起取每 40 个样本中的一帧，使用预测导出时的 IK 和因果起始掩码。报告含有效采样帧等权的 landmark 与指尖距离（毫米）、各官方泛化组内的用户指标和用户等权均值，以及有效帧与距离计数。

分片应来自同一评估运行。工具检查权重 SHA256、重复窗口、窗口总数和有效角度数，记录评估文件、官方实现和手模型的摘要。两侧均缺少权重摘要的历史导出只能核验覆盖。与论文基线比较时，还需对齐划分、训练池、窗口采样、初始姿态和聚合规则。
