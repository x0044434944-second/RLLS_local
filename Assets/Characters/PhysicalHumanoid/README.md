# 物理人物：RLHumanoid

第一版使用 `Assets/Model/Idle (1).fbx` 的外观和骨骼，提供可训练的物理身体和站立任务。包含 16 个刚体、15 个 ConfigurableJoint、32 维连续动作、335 维观察和 65 个显示骨骼绑定，总质量约 70 kg。根骨盆自由参与物理模拟。

当前完成的是人物结构、姿态控制、重置和训练接口。尚未训练出稳定站立、行走或攻击策略。没有训练器或策略模型时，Heuristic 输出零动作，人物会尝试保持目标姿态，但仍可能失去平衡并重置。

## 打开人物

1. 先保存自己当前的场景修改，再打开 `Assets/Scenes/RL/CharacterValidation.unity`。
2. 场景内已有地面、相机、灯光和一个 `RLHumanoid`。Play 时自动恢复站立起始姿态。
3. 在 Scene 视图开启 Gizmos 并选中人物，可以查看碰撞体包围盒、关节轴、锚点和质心。地面支撑接触显示为绿色。
4. 人物 Prefab 位于 `Prefabs/RLHumanoid.prefab`。放到其他场景时保持人物及物理节点单位缩放，并给可行走地面添加 `GroundSurface`。

独立场景里的 `HumanoidSimulationSettings` 在 Play 期间使用 0.01 秒物理步长，退出时恢复之前的值；未修改项目的 TimeManager 和 DynamicsManager 文件。DecisionRequester 每 2 个物理步决策一次，在其间保持动作并持续驱动关节。

## 开始站立训练

在项目根目录的 PowerShell 中执行：

```powershell
.\Tools\MLAgents\train.ps1 .\Tools\MLAgents\config\standing.yaml --run-id standing-001
```

看到训练器监听 `5015` 后，在上述场景按 Play。使用已有的 `.venv-mlagents` 和 CUDA 版 PyTorch；结果写入 `.mlagents/results/standing-001/`。配置中的行为名为 `HumanoidStanding`，目标为 200 万步；本次只运行了短程联动验证，未启动这次正式训练。

中断后恢复同一训练：

```powershell
.\Tools\MLAgents\train.ps1 .\Tools\MLAgents\config\standing.yaml --run-id standing-001 --resume
.\Tools\MLAgents\tensorboard.ps1
```

正式训练后，将可信的 `HumanoidStanding.onnx` 复制到 Assets 内自己的模型目录，等待 Unity 导入，再赋给人物的 `BehaviorParameters.Model`，将 Behavior Type 设为 Inference Only。短程联动验证导出的模型只用于检查训练链路，不代表已经学会站立。

## 结构和可调整项

| 资产或组件 | 用途 |
| --- | --- |
| `Definitions/HumanoidDefinition.asset` | 质量分布、碰撞体尺寸、关节轴、锚点、角度限制和有限驱动增益 |
| `Definitions/StandingPose.asset` | 起始站姿和默认参考关节角，单位为度 |
| `PhysicsBodies` | 平铺的 16 个物理段，通过 connectedBody 组成骨架 |
| `VisualRig` / `PhysicsToSkeleton` | 原模型的蒙皮显示，跟随物理身体 |
| `ReferenceRig` / `ReferencePoseSampler` | 隐藏参考骨架；默认使用 StandingPose |
| `JointPoseController` | 参考姿态加策略角度调整，按限位和动作幅度限制输出 |
| `BodyContactSensor` | 足部支撑、手部外部接触和非足部着地状态 |
| `HumanoidResetter` | 重置全部身体位姿、速度、接触和驱动目标 |
| 手部 `GripAttachment/AttackOrigin` | 后续握持和攻击的挂接位置 |

调整身体定义后，用菜单 `Tools > RL Humanoid > Build Character Assets` 重建 Prefab。重建保留现有 Definition、StandingPose 的调参值和资产 GUID；验证场景仅在不存在时创建。Prefab 的生成内容会被重建，应把持续使用的参数放到定义和姿态资产中。

生成的物理节点以绑定姿态、相同初始旋转建立关节坐标系；起始站姿在运行重置时应用。修改站姿应编辑 StandingPose，而不是把运行后的物理节点旋转保存回 Prefab。模型动画和 Animator 不应同时写入 VisualRig 的骨骼。

默认固定头部与手臂的策略调整，腹部、胸部和腿部参与站立控制；动作接口仍固定为 32 维。需要上肢任务时开启 `JointPoseController.allowUpperBodyActions`。手脚仍然保留物理接触。第一版过滤同一人物内部的碰撞，其他人物之间的碰撞仍有效；可在 Rig 中调整非相邻身体段的自碰撞。

关节动作按 Definition 的身体顺序排列，每个身体依次取 activeAxes 中的 X、Y、Z。观察布局版本为 `physical-humanoid-v1`：根状态 13 + 身体状态 240 + 运动命令 4 + 参考相位 2 + 任务字段 7 + 接触 5 + 上一动作 32 + 参考目标 32 = 335。改变布局或身体数量后，需要同步修改代码并重新训练模型。

## 当前任务边界

站立奖励考虑竖直程度、目标姿态、速度误差、足部滑动、动作幅度和变化；摔倒、非法状态或到达时限后结束并重置。攻击任务字段和挂接点已预留，尚未实现命中奖励与攻击课程。

原 FBX 只有一个 1.95 秒、未设循环的 Idle 片段。默认没有把它当作循环动作；`useIdleReference` 仅用于采样调试。自然行走的下一阶段需要准备合适的 Walk 参考、速度课程和独立评估。

额外外力接口 `ResidualWrenchAdapter` 默认关闭，也未接入策略动作。以后启用时再扩展动作布局及相关惩罚。

已新增独立的障碍行走任务：`ObstacleWalker.prefab` 与 `Assets/Scenes/RL/ObstacleCourse.unity`。此任务使用 34 个动作、430 维观察、真实足部交替计步及 `TorsoResidualController`，默认保留 RFC 辅助，原站立任务的接口不变。训练与评估说明见 [障碍行走说明](../../../Tools/CharacterPlan/WALK_README.md)。

## 验证记录

本机已完成：

- 32 个控制轴逐轴试动，支撑条件下目标角误差最大约 2.9°。
- 3 秒接触模拟保持有限状态，关节锚点分离最大约 4.2 cm；零策略动作下人物会倒下，此项检查的是关节与接触稳定性。
- 30 次重置，残留速度和接触清空，锚点误差最大约 0.16 mm，显示骨骼绑定一致。
- 8 个人物实例完成 2,075 步 CUDA PPO 更新并导出 ONNX。
- 导出的模型在 Unity Barracuda 中实际执行 176 次动作，335 维观察和物理状态保持有限，未拒绝非法动作。
- 原 FBX、原场景文件及未保存状态、项目物理设置和 Packages manifest 保留。

机器报告在 `.mlagents/character/`，包括 `physics-validation.json`、`training-verification.json`、`inference-verification.json`、`preservation-report.json` 和站姿预览 `character-preview.png`；训练测试结果在 `.mlagents/results/humanoid-integration-20261010/`。

Unity 打开且本项目 MCP 已连接时，可按需复查：

```powershell
.\.venv-mlagents\Scripts\python.exe -B .\Tools\CharacterPlan\character_pipeline.py all
.\.venv-mlagents\Scripts\python.exe -B .\Tools\CharacterPlan\character_pipeline.py preview
.\.venv-mlagents\Scripts\python.exe -B .\Tools\CharacterPlan\verify_training.py --run-id humanoid-check-002
.\.venv-mlagents\Scripts\python.exe -B .\Tools\CharacterPlan\verify_inference.py --run-id humanoid-check-002
```

验证不会中断用户已有的 Play 模式。物理测试使用临时独立物理场景；训练测试添加临时人物实例，结束后丢弃测试场景修改并恢复原场景。训练验证必须使用新的 run-id，以保留已有结果。
