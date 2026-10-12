# 障碍行走训练

训练场景：`Assets/Scenes/RL/ObstacleCourse.unity`，包含 16 条独立道路和 16 个人物。人物使用独立的 `ObstacleWalker.prefab`，避免站立 Agent 和行走 Agent 同时控制关节。原始模型与站立场景继续保留。

## 任务与辅助

- 行走行为 `HumanoidObstacleWalk`：430 维观察、34 个连续动作。旧的 335/32 站立模型不能用于此行为。
- 有效步要求真实足部离地、另一脚支撑、落地稳定，以及左右脚在道路前进方向的领先关系交替。还要求足部前移和身体前进；原地踏步、重复落地、同脚连续落地及双脚跳跃不计步。
- RFC 位于胸腰之间，与胸部质心的反向力构成力偶。单个力最大 800 N、实际力矩最大 160 N·m，保留扶正基线及两维策略残差。
- 辅助强度默认 1.0，训练不强制撤除。使用惩罚为每物理秒 `0.005 * (实际力/800 N)^2`；另对残差变化施加轻微惩罚。
- 平地目标速度 0.55 m/s，障碍段 0.45 m/s，接近终点时减速。进度只奖励历史新高，有效交替步另发奖励。完成任务还需满足步数、有效步距离及终点稳定条件。
- 课程顺序：10 秒辅助站立、4 m 平地、7.5 m 低障碍、完整固定道路。课程由平均奖励晋级；评估直接测试完整道路，避免把站立奖励当作行走成功。
- 人物约束求解设置为 64 次位置迭代、16 次速度迭代，作用于人物自身刚体。三种出生朝向各 30 秒承重验证通过，详见 [人物物理检查](MODEL_PHYSICS_AUDIT.md)。训练前会校验 Player 与当前物理资产一致。

## 执行

在项目根目录运行，不需要激活虚拟环境：

```powershell
# Unity 已打开并连上本项目 MCP 时，生成资产、做机械验证、构建独立程序
.venv-mlagents/Scripts/python.exe -B Tools/CharacterPlan/walk_pipeline.py build
.venv-mlagents/Scripts/python.exe -B Tools/CharacterPlan/walk_pipeline.py validate
.venv-mlagents/Scripts/python.exe -B Tools/CharacterPlan/walk_pipeline.py player

# 正式训练：16 路合计 200 万个 Agent 决策步
.venv-mlagents/Scripts/python.exe -B Tools/CharacterPlan/walk_pipeline.py train --run-id obstacle-walk-2m-physics64-20261012

# 意外中断时恢复同一个运行；不会从零开始
.venv-mlagents/Scripts/python.exe -B Tools/CharacterPlan/walk_pipeline.py train --run-id obstacle-walk-2m-physics64-20261012 --resume

# 停止训练更新后，各评估 100 回合：完整道路带 RFC、平地带 RFC、完整道路关闭 RFC
.venv-mlagents/Scripts/python.exe -B Tools/CharacterPlan/walk_pipeline.py evaluate --run-id obstacle-walk-2m-physics64-20261012 --episodes 100
```

配置在 `Tools/MLAgents/config/obstacle-walk.yaml`；每 10 万步保存检查点。最后一批并行轨迹可能让最终步数略超过预算，不追加下一轮训练。继续训练会保持原课程、网络与动作布局；改变布局后必须另起运行。

也可以用 `walk_pipeline.py start --run-id <新运行名>` 自动做短程联动、正式训练、评估和 Unity 模型导入；已完成联动时用 `run` 跳过短程检查。完成后可打开 `Assets/Scenes/RL/ObstacleWalkPreview_2m.unity`，它只包含一条完整道路和带 RFC 的推理人物。

## 隔离与结果

使用项目 `.venv-mlagents` 中原有的 CUDA PyTorch 副本，独立无窗口 Unity 程序位于 `.mlagents/builds/obstacle-walk/`。训练端口 5020、评估端口 5025，均仅监听本机，与编辑器的 5015 分开。限制独立程序的工作线程为 4；缓存、临时文件、模型、逐回合数据和程序日志全部写入 `.mlagents/`。不会安装其他 PyTorch 或修改全局 CUDA。

一个 Unity 程序内批量运行 16 个人物，通过直接环境管理器接入 PPO，保留课程参数及统计通道。脚本为固定 Protobuf 3.20.3 的观察浮点字段启用批量解码；通信格式和数值不变，未升级依赖。独立兼容性验证记录在 `.mlagents/walk/protobuf-validation.json`。

训练日志与 `active-training.json` 在 `.mlagents/walk/`，检查点和 ONNX 在 `.mlagents/results/<run-id>/`。评估报告在 `.mlagents/walk/<run-id>/`，包含成功率、失败原因、进度、有效交替步、双脚腾空事件、速度误差、足滑、胸部倾角、RFC 力 RMS 和饱和比例。

评估复用此固定 ML-Agents 版本的导出随机策略及动作缩放，固定评估随机种子 91，完全关闭梯度和参数更新。评估使用另一进程。关闭 RFC 的结果只表示依赖程度，带 RFC 的表现才是本阶段的正式目标。

当前没有 Walk 动画，使用左右反相的关节参考帮助探索。参考相位本身不发计步奖励。200 万步是本轮预算，不能保证达到课程末级或 80% 通关目标；应依据独立评估决定下一轮修改。

## 后续 50% 目标训练

根据新的继续训练指令，200 万步基线和三组评估保留。后续使用成功率控制课程晋级、渐进障碍高度和终点减速命令，以原完整道路 RFC=1 的两组独立 100 回合评估均超过 50% 为达标条件。详见 [评估与策略](WALK_TARGET50_STRATEGY.md) 和 [实时追加训练记录](WALK_TARGET50_PROGRESS.md)。

```powershell
.venv-mlagents/Scripts/python.exe -B Tools/CharacterPlan/train_walk_target.py --baseline obstacle-walk-2m-physics64-20261012 --target-id walk-target50-physics64-20261012
```

控制器等待基线完成后才开始，每轮新建 50 万步训练目录和配置，继承兼容检查点，保留所有逐回合日志。控制器可在失败后用同一条命令恢复，使用排他锁防止重复启动。正常运行时无需另开第二个控制器。状态见 `.mlagents/walk/target-training.json`；达标并通过 Unity 推理验证后自动结束。

训练当前按用户要求暂停。已将第 4 轮模型应用到 `Assets/Scenes/RL/ObstacleWalkPreview_Best.unity`，它使用单个人物、完整原高度道路、RFC=1 和 InferenceOnly，不进行训练更新；打开后按 Play 即可观察。此模型最近完整道路评估为 15%，尚未达到 50% 目标。第 5 轮在首个检查点之前结束，日志保留，恢复来源为第 4 轮完整检查点。

暂停后普通启动命令不会重新开始训练。用户明确要求恢复时，先退出 Play Mode，再运行同一命令并加 `--resume`。没有检查点的中断目录保留，新运行使用 `-retry` 后缀；不会覆盖原日志。
