# STS2 Deep RL (`sts2-rl`)

面向 **《杀戮尖塔 2》（Slay the Spire 2）** 的严格 POMDP 深度强化学习训练管线与零依赖游戏内 AI 助手 / 自动游玩 Mod（`Sts2AiAutoPlay`）。

## 核心特性

- **严格 POMDP 公平观测**：只提取玩家 UI 可见的白名单状态，Actor 与 Critic 共享完全一致的观测张量；不读取 RNG、抽牌顺序、未揭示事件或未来掉落。
- **跨语言二进制线协议与零拷贝特征流**：C#（.NET 9）与 Python（3.12）共享版本化 Schema（`schemas/observation_v4.json`，含当前幕 Boss 遭遇 ID、敌人多意图位掩码、公开怪物行动模式预测 `FORECAST`、事件选项语义、被动致死与目标预览特征）与紧凑二进制帧协议，支持由 `Sts2Rl.HeadlessHost` / `Sts2Rl.Bridge` 通过共享的 `NativeFeaturePayload` 直接流式传输原生 C# **100 维公平 CALC/DAG/FORECAST 特征张量**（可选 `--headless-stdio` 零 TCP 管道），消除 Python GIL 瓶颈。
- **Entity-Token Transformer v3 + HL-Gauss Critic + SpireNet 配方 PPO**：采用 SpireNet 风格 v3 模型（`--model-preset 4m/5m/12m/19m`）与标量/HL-Gauss 51-bin 分布式 Critic（支持 `--migrate-hlgauss` 标量到 51-bin 无损热迁移）；支持 `--recipe spirenet` 一键启用无偏势能奖励（`--reward-preset unbiased`，线性 `[-0.5, 2.5]`，`shaping_min_scale=1.0`，`hard_seed_prob=0.0`）、EMA 行为权重采样（`--acting-weights ema`）、分离式 `gae_gamma=1.0 / lam=0.99`、整局门控跨段 GAE 拼接（`EpisodeGatedRolloutBuffer`）、`uniform_kl_by_screen` 防坍塌势垒、无偏大逻辑 Minibatch + 长度齐整 Micro-batch 梯度累积（零拷贝 `GpuSampleBlock` 直传与可选 `--learner-cuda-graphs` 训练期分桶 CUDA Graph）与战斗态序列瘦身（战斗中省略冗余 `MasterDeck` 与非当前 `MapNode` token）；内置动作掩码、Macro/Micro 双流 GAE、EMA、PopArt、多任务辅助头（`P(win)` / 战后血量 / 剩余层数）、结构化实体先验（`schemas/entity_priors_v1.json`）、自动进阶课程学习（`curriculum.py`）、Kickstart 蒸馏（`kickstart.py`）、困难训练种子回放、配对评估（`eval.py --compare` / `--panel dev|blind`）与 `A0→A20` 自动进阶爬梯。
- **零外部依赖玩家 Mod（`Sts2AiAutoPlay`）**：将训练好的模型导出为 `.s2m`（v2 FP16，兼容 v1）或纯 .NET SIMD 推理的 SpireNet `.snm` 权重（单人自动加载 6 角色专精模型，多人按人数优先路由 `COOP_2P.snm` / 通用 `COOP.snm`），在纯 .NET 9 SIMD 引擎中本地推理（无需 Python / PyTorch / CUDA），提供可自由拖动、自动记忆位置与透明度的现代化 HUD（分段模式直达切换、KPI 卡片展示 `Win %` / `V` / `Est.HP` / `+Floors`、带概率进度条且可点击执行的 Top-5 推荐列表、战斗内 `CardSelect` 自动出牌与仅本地席位的分级悬浮角标），内置多人队友状态/投票观测编码、单人/多人 Save & Load 重载韧性（`SaveLoadGuard`）与联机协同让先（`CoopYieldGuard`），支持单人与多人联机协作。
- **SpireNet 19M 多人合作微调与自动驾驶管线**：复用 `third_party/spirenet` 异步 PPO 栈（`spirenet_coop_finetune.py`），支持 2P/3P/4P 全 6 角色 A10 微调（含 `full` 与纯 2P 专用 `full_2p` 档位）、Named Pipe 高吞吐与双 CUDA Graphs；配套 `spirenet_coop_autopilot.py`（`--party-mode {mixed,2p,4p}`、混合 2P/3P/4P Stage 4 自适应课程热更新、子进程隔离盲测与 `COOP.snm` / `COOP_2P.snm` 门控部署）、`eval_coop_vs_specialists.py`（6 专精配对盲测基线）与 `spirenet_tb_bridge.py`（轻量 TensorBoard 桥接）。详见 [docs/SPIRENET_COOP.md](./docs/SPIRENET_COOP.md)。

## 目录结构

```text
.
├── src/
│   ├── Sts2Rl.Contracts/      # 观测快照 DTO、二进制编解码、动作空间与种子域契约
│   ├── Sts2Rl.GameCore/       # 游戏状态提取（FairPlayProjection）、动作执行与核心适配
│   ├── Sts2Rl.Bridge/         # Godot 无头游戏 Worker 桥接 Mod（TCP 通信、零拷贝原生特征流、防孤儿、VFX/顿帧/录像/存档跳过）
│   ├── Sts2Rl.HeadlessHost/   # 纯 .NET 9 无 Godot 高速无头宿主（基于 MIT 许可 SpireHost.Core+Driver，~145 MiB/worker）
│   ├── Sts2Rl.Inference/      # 纯 .NET 9 SIMD 神经网络推理引擎（支持 .s2m 与原生 SpireNet .snm 权重）与玩家端 UXGuard
│   ├── Sts2Rl.SpireObs/       # MIT 许可 SpireHost.Obs 观测编码与单人实时界面扫描/执行适配层（零 System.IO/Win32）
│   ├── Sts2Rl.PlayerMod/      # 玩家端 Mod（Sts2AiAutoPlay：可拖动中英自适应 HUD、热键、Advisor/AutoPlay 双引擎调度）
│   └── Sts2Rl.VocabExporter/  # 游戏静态词表导出工具（生成 vocab_v1.json）
├── python/
│   ├── sts2_rl/               # 协议解码、特征工程、Transformer 模型、PPO 训练与评估、模型导出
│   └── tests/                 # Python 单元测试与防泄漏/一致性契约测试
├── tests/
│   └── Sts2Rl.Tests/          # C# 契约测试（Hidden-State Invariance、Canary 审计等）
├── schemas/                   # 冻结的观测协议、词表、种子域与 Canary 白名单 Schema
├── scripts/
│   ├── package_player_mod.ps1 # 一键构建 Mod、导出 model.s2m 并生成安装包
│   └── sync_workshop_i18n.ps1 # 按 Steam API 语言逐个同步创意工坊多语言标题与描述
└── docs/
    ├── GUIDE.md               # 项目介绍、上手教学与训练/评估指南
    └── SPIRENET_COOP.md       # SpireNet 19M 多人合作微调、自动驾驶与基准评估指南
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
# 如需指定训练好的 .pt checkpoint 或 SpireNet rf=795 权重（导出为 models/<CHARACTER>.snm）：
.\scripts\package_player_mod.ps1 -CheckpointPath <path\to\checkpoint.pt> -SpireNetCheckpoint <path\to\ironclad-4m-ema.pt> -Dtype fp16
```

打包产物同时输出至两处：
- 本地一键安装包：`dist\Sts2AiAutoPlay\`（运行其中的 `Install_Sts2AiAutoPlay.bat` 即可安装到游戏目录）
- Steam Workshop 纯净工作区：`dist\Sts2AiAutoPlay_Workshop\`（内置规则 1–5 PE 元数据自检，可直接执行 `ModUploader.exe upload -w dist\Sts2AiAutoPlay_Workshop` 与 `ModUploader.exe status -w dist\Sts2AiAutoPlay_Workshop`）
- 多语言创意工坊文案同步：仓库内置 10 种 Steam 语言文案（[workshop/i18n/](src/Sts2Rl.PlayerMod/workshop/i18n/)），上传主包后运行 `.\scripts\sync_workshop_i18n.ps1`（支持 `-DryRun` 校验与 `-Languages schinese,english` 筛选），通过 `ISteamUGC::SetItemUpdateLanguage` 写入，使各语言用户仅看到对应语言的标题与描述

游戏内热键与 HUD 交互：
- `F7`：单步执行当前 AI 最优动作（也可在 HUD 中点击 `Step [F7]` 或直接点击 Top-5 推荐列表中的任意动作立即执行）
- `F8`：切换模式（`OFF` / `ADVISOR` / `AUTO COMBAT` / `AUTO FULL RUN`，HUD 顶部提供一键直达分段切换条）
- `F9`：切换自动操作速度（`0.10s` / `0.25s` / `0.45s` / `0.80s` / `1.50s` / `2.50s`，HUD 速度按钮支持左键下一档、右键上一档并自动记忆）
- `F10`：折叠 / 展开 AI HUD 面板（拖动标题栏可自由移动并经由官方 `ModStorage` 自动保存位置与偏好，双击标题栏复位至右上角；支持透明度切换与 `Guard` / `Tags` 悬浮角标开关）
- 按角色与人数自动切换模型：单人优先加载 `models\<CHARACTER>.snm`（原生纯 .NET 9 SIMD 推理的 MIT SpireNet `v2.1` 全 6 角色 19M 权重：铁甲 87.6% / 静默 89.9% / 机器人 90.4% / 储君 86.8% / 亡灵 81.7% / 愚者 72.6% A10 胜率）；多人联机优先按人数路由 `models\COOP_2P.snm` / 通用 `models\COOP.snm`，再回退至角色专精 `.snm`（以 `TEAM` 视角编码队友可见手牌/牌堆/状态/投票，仅控制本地席位并过滤本地悬浮角标）；未命中时回退至 `models\<CHARACTER>.s2m` / `model.s2m`

## 致谢与开源署名 / Credits

- **SpireNet & spire-advisor (`YuuLuo`, MIT License)**：本仓库纯 .NET 9 推理引擎所支持的 `.snm` 模型架构、6 角色 v2.1 专精预训练权重、`Sts2Rl.SpireObs` 公平观测编码层及 `Sts2Rl.HeadlessHost` 无头宿主衍生自 [YuuLuo/spirenet](https://github.com/YuuLuo/spirenet) 与 [YuuLuo/spire-advisor](https://github.com/YuuLuo/spire-advisor)（MIT License, Copyright (c) 2026 YuuLuo）。完整开源声明见 [THIRD_PARTY_NOTICES.md](./THIRD_PARTY_NOTICES.md)。

## 延伸文档

- 面向人类的介绍与上手教学：[docs/GUIDE.md](./docs/GUIDE.md)
- SpireNet 19M 多人合作微调、自动驾驶与基准评估：[docs/SPIRENET_COOP.md](./docs/SPIRENET_COOP.md)
- AI 编程代理指引：[AGENTS.md](./AGENTS.md)
