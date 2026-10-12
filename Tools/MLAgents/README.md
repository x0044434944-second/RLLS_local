# 本项目 ML-Agents 训练环境

保留 Unity 2022.3.33f1、`com.unity.ml-agents 2.0.2` 和 Barracuda 3.0.0。Python 训练端使用与 Unity 包元数据一致的 [ML-Agents 0.26.0 源码](https://github.com/Unity-Technologies/ml-agents/tree/04653e822b9fbca2e276f20ce80e07afe318aa85)，固定提交 `04653e822b9fbca2e276f20ce80e07afe318aa85`，通信 API 为 1.5.0。

| 部分 | 本项目版本 |
| --- | --- |
| Python | 3.12.10 |
| ML-Agents / ML-Agents Envs | 0.26.0，项目内适配副本 |
| PyTorch | 现有安装的 2.13.0+cu130，复制到独立环境 |
| CUDA runtime | 13.0，随现有 PyTorch 提供 |
| NumPy | 1.26.4 |
| Protobuf / gRPC | 3.20.3 / 1.62.3 |
| ONNX / TensorBoard | 1.17.0 / 2.16.2 |

这套组合包含本项目的兼容性修改，并非上游原样支持的版本组合。验证覆盖连续动作 PPO、CUDA 更新、检查点恢复、旧 ONNX 导出和 Unity Barracuda CPU 推理；使用其他算法、视觉观察或循环网络时，应再验证对应训练任务。

## 隔离范围

- `.venv-mlagents`：独立 Python 环境，禁止读取全局 `site-packages`。现有 CUDA torch 的代码、DLL 和包元数据直接复制到此处，约需 2.71 GiB；没有安装另一份 torch 版本。
- `.mlagents/source`：固定版本上游源码，保持干净。
- `.mlagents/compat`：从上游复制后自动应用修改，再以 editable 方式安装。
- `.mlagents/results`、`.mlagents/cache`、`.mlagents/uv-cache`、`.mlagents/tmp`：训练结果、缓存和临时文件。
- 训练 gRPC 仅监听 `127.0.0.1:5015`；项目设置资产为 `Assets/MLAgents/TrainingSettings.asset`。
- 障碍行走的独立程序使用本机 5020 训练端口和 5025 评估端口，与编辑器训练分离；使用说明见 [障碍行走说明](../CharacterPlan/WALK_README.md)。
- TensorBoard 默认监听 `127.0.0.1:6007`。Unity MCP 使用另一独立 Python 环境和端口 `18765`，见 `../UnityMCP/README.md`。

启动脚本只设置当前进程及其子进程的环境变量。安装过程不改全局 Python 包、CUDA 驱动、PATH 或其他 Unity 项目的配置。运行目录已加入 `.gitignore`；应提交本目录脚本、锁定文件和 Unity 设置资产。

## 使用

无需激活虚拟环境。在项目根目录的 PowerShell 中运行：

```powershell
# 查看训练器参数
.\Tools\MLAgents\train.ps1 --help

# 正式训练：替换成任务的 YAML 配置文件
.\Tools\MLAgents\train.ps1 .\config\your-agent.yaml --run-id first-run

# 继续同一训练记录
.\Tools\MLAgents\train.ps1 .\config\your-agent.yaml --run-id first-run --resume

# 查看训练曲线
.\Tools\MLAgents\tensorboard.ps1
```

默认训练设备为 CUDA，输出在 `.mlagents/results/<run-id>/`。编辑器训练时先启动训练器，看到 `Listening on port 5015` 后再按 Unity Play。`BehaviorParameters.BehaviorName` 必须与 YAML 的 `behaviors` 名称一致。

当前原始 SampleScene 没有任务 Agent。已新增物理人物与独立站立场景 `Assets/Scenes/RL/CharacterValidation.unity`，其训练配置为 `Tools/MLAgents/config/standing.yaml`，使用说明见 [物理人物 README](../../Assets/Characters/PhysicalHumanoid/README.md)。环境验证另外建立临时 Agent 场景，验证结束后删除；`smoke.yaml` 是环境测试配置，不代表正式任务的训练参数。

## 重建

```powershell
.\Tools\MLAgents\setup.ps1

# 如果现有 CUDA torch 位于另一解释器，可显式传入
.\Tools\MLAgents\setup.ps1 -Python 'C:\path\to\Python312\python.exe'
```

源解释器必须为 Python 3.12，且已安装 `torch==2.13.0+cu130`。脚本不会下载或替换 torch；版本不符时会停止。`requirements.lock` 包含其他全部依赖版本；安装使用 `--no-deps`，避免解析器覆盖复制的 torch。`requirements.in` 记录主要依赖选择。安装器 uv 固定为 0.10.8。

所有源码适配集中在 `prepare.py`：替换 Python 3.12 移除的版本接口和插件发现接口、适配 cattrs 类型注册、替换 NumPy 旧别名、固定 gRPC 本地地址、显式读取可信本地检查点，以及保留 `dynamo=False` 的旧 ONNX 导出路径。不要直接修改 `.mlagents/compat`；重建时会从上游副本重新生成。

## 验证与记录

```powershell
# 检查版本、环境隔离、GPU 实际运算和 YAML 解析
.\.venv-mlagents\Scripts\python.exe -B .\Tools\MLAgents\check_environment.py

# Unity 已打开且此项目的 MCP 已连接时，重新做完整联动验证
.\.venv-mlagents\Scripts\python.exe -B .\Tools\MLAgents\verify_unity.py all --run-id validation-002
```

完整联动验证在附加临时场景中建立 8 个 Agent，训练至约 1024 步，恢复检查点并续训至约 1536 步，再检查 ONNX 并在 Barracuda 中执行推理。它检查原场景路径与未保存状态，恢复后删除 `Assets/__MLAgentsValidation`。使用新的 `run-id` 防止覆盖已有验证结果。

机器检查记录为 `.mlagents/environment-verification.json` 和 `.mlagents/unity-verification.json`，训练详细日志为 `.mlagents/smoke-training.log`、`.mlagents/smoke-resume.log`。验证意外中断时，可运行 `verify_unity.py cleanup --run-id <同一验证编号>` 清理本工具拥有的临时资产。

本机已通过实际验证：RTX 5070 Laptop GPU CUDA 运算；PPO 训练至 1036 步并续训至 1567 步；检查点包含 `cuda:0` 张量；21 层 ONNX 模型成功导入，Unity 推理执行 224 次动作且无非有限值。TensorBoard 已通过 HTTP 读取这次训练的曲线，记录在 `.mlagents/tensorboard-verification.json`；检查后已停止临时 TensorBoard 服务。安装脚本重复执行、全局包版本保持不变、原场景恢复和临时资产清理均已核验。

检查点恢复使用 `weights_only=False` 以兼容旧训练器；仅恢复自己产生或来源可信的 `.pt` 文件。
