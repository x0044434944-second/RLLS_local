# New_RL 的 Unity MCP

使用 [CoplayDev/unity-mcp v10.3.0](https://github.com/CoplayDev/unity-mcp/releases/tag/v10.3.0)，固定源码提交 `aa5fc638d623f56178d50329d9ad8c541a57fe66`。支持项目当前的 Unity 2022.3.33f1。

## 使用

打开项目后，插件自动启动隐藏的本机服务并连接。Unity 菜单 `Window > MCP for Unity` 可以查看连接状态；需要重新连接时使用 `Tools > Unity MCP > Connect Project`。

项目客户端配置在 `.codex/config.toml` 和 `.vscode/mcp.json`，服务器名为 `unityMCP_New_RL`，地址为 `http://127.0.0.1:18765/mcp`。Codex 只在受信任的项目中加载项目配置；安装后重新打开本项目的客户端会话以加载 MCP。没有修改用户全局客户端配置。

## 隔离方式

- Python 运行环境：`.unity-mcp/venv`；安装工具：`.unity-mcp/bootstrap`；依赖版本由固定提交的 `Server/uv.lock` 锁定。
- Unity 包：`.unity-mcp/unity-package`，通过本项目 `Packages/manifest.json` 的本地路径引用。保留上游许可证，`prepare.py` 可重建所有补丁。
- 缓存、日志、PID 和启动锁保存在 `.unity-mcp/`，已加入 Git 忽略；Unity 原有生成目录也已加入忽略。
- 服务只监听回环地址，使用独立端口；WebSocket 注册时校验完整项目路径，其他 Unity 项目会被拒绝。默认实例绑定当前项目的路径哈希。
- Unity MCP 的 EditorPrefs 键按项目路径哈希分隔；停用全局客户端自动改写和遥测。关闭会写入 Unity 全局交互设置的测试加速选项，保留正常测试执行。插件 Runtime 程序集限制为 Editor 平台，避免进入游戏构建。
- 编辑器退出时停止经身份校验的本项目服务。崩溃后可用下方命令停止。启动锁避免域重载生成重复服务。

这是依赖与项目连接范围的隔离。MCP 工具在本机 Unity 编辑器的权限下执行，并不是操作系统沙箱。

## 重建与检查

首次在另一台机器检出项目，先在 PowerShell 执行，再打开 Unity：

```powershell
.\Tools\UnityMCP\setup.ps1
```

需要 Python 3.10+ 和 Git。安装不改变全局 Python、Git、PATH 或 Codex 配置；Git 的 TLS 后端和目录所有权例外只应用于当前命令。当前机器使用 Python 3.12.10。

```powershell
# 启动 / 检查本项目服务
.\.unity-mcp\venv\Scripts\python.exe .\Tools\UnityMCP\server.py --ensure

# 验证 MCP 握手、其他项目被拒绝、当前实例与场景读取（不改变场景）
.\.unity-mcp\venv\Scripts\python.exe .\Tools\UnityMCP\verify.py

# 停止本项目服务
.\.unity-mcp\venv\Scripts\python.exe .\Tools\UnityMCP\server.py --stop
```

验证结果写入 `.unity-mcp/verification.json`。服务日志位于 `.unity-mcp/logs/`。若端口已被其他服务占用，启动失败且不会停止该服务；更换端口时同时修改 `settings.json` 与两个项目客户端配置。

本机已完成 Unity 编译、MCP 握手、49 个工具发现、单一 `New_RL` 实例连接、默认场景读取和其他项目注册拒绝验证。Python 依赖一致性检查通过。

## 初步项目检查

- Unity 2022.3.33f1，3D 默认场景 `Assets/Scenes/SampleScene.unity`。
- 已安装 Unity ML-Agents 2.0.2；未发现自定义 C# 业务脚本。
- 构建场景列表目前为空，后续构建游戏时需要添加场景。
- 原项目尚无 `.gitignore`，本次补上 Unity 生成目录及 MCP 本地环境的忽略规则。
- 本次不升级 Unity 或 ML-Agents，也不修改默认场景内容。
