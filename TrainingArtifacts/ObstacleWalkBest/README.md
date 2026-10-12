# 当前最佳行走模型快照

运行：`walk-target50-physics64-20261012-r004`。训练当前暂停；本目录是可审查的保存快照，不会启动或恢复训练。

| 文件 | 内容 |
| --- | --- |
| `checkpoint.pt` | 原运行的完整 ML-Agents 检查点，供后续初始化兼容训练 |
| `training-config.yaml` | 此轮实际训练配置：Stage 3、横跨障碍高度系数 0.5 |
| `evaluation.json` | 原高度完整道路、RFC=1、种子 91、冻结策略 100 回合的统计 |
| `evaluation-episodes.jsonl` | 上述评估的逐回合记录 |
| `standing-validation.json` | 64/16 求解配置的承重、交替步、RFC 与终点命令验证 |
| `unity-inference.json` | 导出模型在 Unity 中的推理联动验证 |
| `manifest.json` | 运行、已保存训练量和文件 SHA-256 |

评估为 **15/100 成功（15%）**，不是达标模型。训练可降低障碍高度，评估和预览均保留完整原高度道路。当前推理模型为 [`HumanoidObstacleWalk_Best.onnx`](../../Assets/Characters/PhysicalHumanoid/Models/HumanoidObstacleWalk_Best.onnx)，预览为 [`ObstacleWalkPreview_Best.unity`](../../Assets/Scenes/RL/ObstacleWalkPreview_Best.unity)。

逐回合文件保留原始 116 条记录。评估器在达到预算后关闭 16 路并行环境，关闭期间也会追加结束记录；统计与原评估器一致，仅使用按日志顺序的前 100 回合。

若以后明确决定继续训练，先按 [环境说明](../../Tools/MLAgents/README.md) 重建隔离环境。可将本目录的 `checkpoint.pt` 复制到 `.mlagents/results/imported-best/HumanoidObstacleWalk/checkpoint.pt`，在新训练运行中使用 `--initialize-from imported-best`。检查点要求相同的观察、动作和网络布局；初始化新运行会重新计步。

该快照没有包含完整历史运行目录，不能直接在新机器上恢复原来的多轮控制器状态。原机器的全部运行目录与暂停标记仍保存在 `.mlagents/` 中；原控制器只有在明确加上 `--resume` 后才会继续。
