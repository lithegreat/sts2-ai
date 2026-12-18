# STS2 Deep RL (`sts2-rl`)

面向 **《杀戮尖塔 2》（Slay the Spire 2）** 的严格 POMDP 深度强化学习训练管线与零依赖游戏内 AI 助手 / 自动游玩 Mod（`Sts2AiAutoPlay`）。

## 核心特性

- **严格 POMDP 公平观测**：只提取玩家 UI 可见的白名单状态，Actor 与 Critic 共享完全一致的观测张量；不读取 RNG、抽牌顺序、未揭示事件或未来掉落。
- **跨语言二进制线协议与零拷贝特征流**：C#（.NET 9）与 Python（3.12）共享版本化 Schema（`schemas/observation_v1.json`、`observation_v2.json`）与紧凑二进制帧协议，支持由 `Sts2Rl.Bridge` 直接流式传输原生 C# 特征张量，消除 Python GIL 瓶颈。
- **Entity-Token Transformer + PPO/PPG**：基于 `F.scaled_dot_product_attention` 与 `bf16` 混合精度训练，内置动作掩码、GAE、EMA、PopArt 价值归一化、长度分桶（length-bucketing）、结构化实体先验（`schemas/entity_priors_v1.json`）、困难训练种子回放（hard-seed replay）、显存预算保护（`--max-vram-fraction`）、课程学习热启动（`--init-weights`）及可选 Steam 好友实时状态展示（`--steam-presence`）。
- **零外部依赖玩家 Mod（`Sts2AiAutoPlay`）**：将训练好的模型导出为 `.s2m`（FP16），在纯 .NET 9 SIMD 引擎中本地推理（无需 Python / PyTorch / CUDA），支持单人与多人联机协作。

## 目录结构

```text
.
├── src/
│   ├── Sts2Rl.Contracts/      # 观测快照 DTO、二进制编解码、动作空间与种子域契约
│   ├── Sts2Rl.GameCore/       # 游戏状态提取（FairPlayProjection）、动作执行与核心适配
│   ├── Sts2Rl.Bridge/         # 无头游戏 Worker 桥接 Mod（TCP 通信、零拷贝原生特征流、防孤儿、VFX/顿帧跳过与两段式空闲帧率节流）
│   ├── Sts2Rl.Inference/      # 纯 .NET 9 SIMD 神经网络推理引擎（读取 .s2m 权重）
│   ├── Sts2Rl.PlayerMod/      # 玩家端 Mod（Sts2AiAutoPlay：HUD、热键、Advisor/AutoPlay）
│   └── Sts2Rl.VocabExporter/  # 游戏静态词表导出工具（生成 vocab_v1.json）
├── python/
│   ├── sts2_rl/               # 协议解码、特征工程、Transformer 模型、PPO 训练与评估、模型导出
│   └── tests/                 # Python 单元测试与防泄漏/一致性契约测试
├── tests/
│   └── Sts2Rl.Tests/          # C# 契约测试（Hidden-State Invariance、Canary 审计等）
├── schemas/                   # 冻结的观测协议、词表、种子域与 Canary 白名单 Schema
├── scripts/
│   └── package_player_mod.ps1 # 一键构建 Mod、导出 model.s2m 并生成安装包
└── docs/
    ├── PHASE0_RECON.md        # 环境侦察与游戏程序集事实
    └── PHASE1_CONTRACT.md     # 观测协议与防泄漏契约说明
```

## 环境要求

- **操作系统**：Windows 11 原生（PowerShell 7）
- **.NET SDK**：`9.0.321`（由 `global.json` 锁定）
- **Python**：`3.12`（推荐使用 `.venv` 虚拟环境）
- **GPU / PyTorch**：支持 CUDA 的 NVIDIA GPU（如 `cu128` 索引安装 `torch`）
- **游戏**：本地已安装 Steam 版 *Slay the Spire 2*

## 快速开始

### 1. 初始化 Python 环境

```powershell
py -3.12 -m venv .venv
$env:PYTHONUTF8 = "1"
$env:PYTHONIOENCODING = "utf-8"
& .\.venv\Scripts\python.exe -m pip install --upgrade pip
& .\.venv\Scripts\python.exe -m pip install torch --index-url https://download.pytorch.org/whl/cu128
& .\.venv\Scripts\python.exe -m pip install numpy pytest tensorboard
```

### 2. 运行测试

```powershell
# Python 测试
$env:PYTHONUTF8 = '1'; $env:PYTHONIOENCODING = 'utf-8'
Push-Location python
& 'D:\ss_ai\.venv\Scripts\python.exe' -m pytest -q
Pop-Location

# C# 契约测试
$env:DOTNET_NOLOGO = '1'; $env:DOTNET_CLI_TELEMETRY_OPTOUT = '1'
dotnet run --project 'tests\Sts2Rl.Tests\Sts2Rl.Tests.csproj' --configuration Release
```

### 3. 打包玩家端 Mod（`Sts2AiAutoPlay`）

```powershell
.\scripts\package_player_mod.ps1 -Dtype fp16
# 如需指定训练好的 checkpoint：
.\scripts\package_player_mod.ps1 -CheckpointPath <path\to\checkpoint.pt> -Dtype fp16
```

打包产物输出至 `dist\Sts2AiAutoPlay\`，运行其中的 `Install_Sts2AiAutoPlay.bat` 即可安装到游戏目录。

游戏内热键：
- `F8`：切换模式（`OFF` / `ADVISOR` / `AUTO COMBAT` / `AUTO FULL RUN`）
- `F9`：切换自动操作速度（`0.15s` / `0.45s` / `0.90s`）
- `F10`：折叠 / 展开 AI HUD 面板

## 延伸文档

- 面向人类的介绍与上手教学：[docs/GUIDE.md](./docs/GUIDE.md)
- 架构与环境侦察：[docs/PHASE0_RECON.md](./docs/PHASE0_RECON.md)
- 观测协议与防泄漏契约：[docs/PHASE1_CONTRACT.md](./docs/PHASE1_CONTRACT.md)
- AI 编程代理指引：[AGENTS.md](./AGENTS.md)
