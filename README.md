# RLLS
A locomotion system based on reinforced learning

基于 Unity 和 ML-Agents 的物理人物行走实验。人物使用关节控制、双腿交替迈步判定和胸腰间 RFC 辅助，在固定障碍道路上训练。

## 查看当前模型

1. 使用 Unity **2022.3.33f1**。
2. 首次检出后，在项目根目录用 PowerShell 运行 `./Tools/UnityMCP/setup.ps1`，重建项目隔离的本地 Unity MCP 包，再打开 Unity 项目。项目的 `Packages/manifest.json` 引用了此本地包。
3. 打开 [ObstacleWalkPreview_Best.unity](Assets/Scenes/RL/ObstacleWalkPreview_Best.unity)，按 **Play**。

预览使用单个人物、完整原高度道路、RFC=1 和 `InferenceOnly`。推理不需要启动 Python 训练器；查看场景也不会恢复训练。

## 模型状态

截至 2026-10-12，训练按用户要求暂停。当前最佳模型来自 `walk-target50-physics64-20261012-r004`，保存的累计训练量为 **4,000,311 个 Agent 决策步**，16 路合计。完整原高度道路冻结评估 **100 回合成功 15 回合（15%）**，尚未达到超过 50% 的目标。

- 当前 ONNX：[HumanoidObstacleWalk_Best.onnx](Assets/Characters/PhysicalHumanoid/Models/HumanoidObstacleWalk_Best.onnx)。
- 200 万步基线 ONNX：[HumanoidObstacleWalk_2m.onnx](Assets/Characters/PhysicalHumanoid/Models/HumanoidObstacleWalk_2m.onnx)。
- 当前最佳检查点、配置和评估证据：[TrainingArtifacts/ObstacleWalkBest](TrainingArtifacts/ObstacleWalkBest/README.md)。
- 训练进度与策略：[进度](Tools/CharacterPlan/WALK_TARGET50_PROGRESS.md)、[策略](Tools/CharacterPlan/WALK_TARGET50_STRATEGY.md)。

第 5 轮在首个检查点之前结束，未作为已保存的训练量或当前模型提交。模型仍依赖 RFC，动态行走和越障的平衡能力需要继续训练。

## 项目与环境

人物为 16 个刚体、15 个关节，总质量约 70 kg；人物自身物理求解迭代为 **64/16**。三种出生朝向各通过 30 秒固定站姿承重验证。行走行为使用 **430 维观察、34 维连续动作**，RFC 上限为 **800 N / 160 N·m**。

- [人物结构与使用](Assets/Characters/PhysicalHumanoid/README.md)
- [物理配置诊断](Tools/CharacterPlan/MODEL_PHYSICS_AUDIT.md)
- [障碍行走与训练](Tools/CharacterPlan/WALK_README.md)
- [ML-Agents 环境重建](Tools/MLAgents/README.md)
- [Unity MCP 隔离与重建](Tools/UnityMCP/README.md)

Python 训练端为项目内适配的 ML-Agents 0.26.0，Unity 包为 2.0.2。`Tools/MLAgents/setup.ps1` 从已有 Python 3.12 环境复制 `torch==2.13.0+cu130`，其余依赖按锁定文件安装；不下载或替换 PyTorch。

仓库包含 Unity 资产、场景、ONNX、训练工具、固定依赖配置及精选训练产物。本地虚拟环境、依赖源码副本、Unity 缓存、独立程序构建和运行日志均由 `.gitignore` 排除。
