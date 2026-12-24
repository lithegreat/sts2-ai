[English](./README.md) | **简体中文**

# STS2 Deep RL (`sts2-rl`)

[![Steam 创意工坊订阅](https://img.shields.io/steam/subscriptions/3858623880?style=flat-square&logo=steam&label=subscribers)](https://steamcommunity.com/sharedfiles/filedetails/?id=3858623880)
[![Steam 创意工坊收藏](https://img.shields.io/steam/favorites/3858623880?style=flat-square&logo=steam&label=favorites)](https://steamcommunity.com/sharedfiles/filedetails/?id=3858623880)
[![Steam 创意工坊浏览](https://img.shields.io/steam/views/3858623880?style=flat-square&logo=steam&label=views)](https://steamcommunity.com/sharedfiles/filedetails/?id=3858623880)

面向 **《杀戮尖塔 2》（Slay the Spire 2）** 的 **SpireNet 单人推理 + 多人合作（Co-op）深度强化学习微调管线** 与零依赖游戏内 AI 助手 / 自动游玩 Mod（`Sts2AiAutoPlay`）。

> **技术路线**：单人模式直接内置纯 .NET 9 SIMD 推理的 **SpireNet 全 6 角色专精模型（`.snm`）**；多人联机模式基于 **SpireNet 19M** 与 `third_party/spirenet` 异步 PPO 栈进行 **2P / 3P / 4P A10 合作强化学习微调**，导出为 `COOP.snm` / `COOP_2P.snm` 后由玩家端 Mod 开箱即用。

## 核心特性

- **严格 POMDP 公平观测**：仅提取玩家 UI 可见的白名单状态（通过 `Sts2Rl.SpireObs` 编码当前手牌、血量、敌人意图、公开牌堆多重集、地图与联机队友可见状态/投票），不读取 RNG、抽牌顺序、未揭示事件或未来掉落。
- **单人开箱即用（SpireNet 6 角色专精）**：内置纯 .NET 9 SIMD 推理引擎（`Sts2Rl.Inference/SpireNet/`），将 MIT 许可的 SpireNet `v2.2` 全 6 角色专精权重导出为紧凑 int8/FP16 `.snm` 文件（A10 综合胜率 91.83%：机器人 95.6% / 静默 94.3% / 储君 93.4% / 亡灵 92.1% / 铁甲 91.9% / 愚者 83.7%），无需 Python / PyTorch / CUDA 即可在游戏内以毫秒级延迟本地推理。
- **基于 SpireNet 的多人合作（Co-op）微调与自动驾驶管线**：复用 `third_party/spirenet` 异步 PPO 栈（`spirenet_coop_finetune.py`），支持 2P / 3P / 4P 全 6 角色 A10 微调（含 `lite`、`full`、纯 2P `full_2p` 与 28GB WSL 内存档 `full_2p_wsl`；WSL 档使用 64 个并行环境）、Named Pipe / stdio 高吞吐与双 CUDA Graphs；配套 `spirenet_coop_autopilot.py`（`--party-mode {mixed,2p,4p}`、4 阶段自适应课程热更新、严格隔离评估种子域 `[0x80000000, 0xFFFFFFFF]` 的子进程盲测与 `COOP.snm` / `COOP_2P.snm` 门控部署）、`eval_coop_vs_specialists.py`（6 专精配对盲测基线）、`train_ab.py`（训练 A/B 与吞吐对比）、`spirenet_tb_bridge.py`（轻量 TensorBoard 桥接）与 `steam_presence.py`（Steam 好友训练状态展示）。详见 [docs/SPIRENET_COOP.md](./docs/SPIRENET_COOP.md)。
- **零外部依赖玩家 Mod（`Sts2AiAutoPlay`）**：仅包含 3 个纯托管 .NET 9 DLL（`Sts2AiAutoPlay.dll`、`Sts2Rl.Inference.dll`、`Sts2Rl.SpireObs.dll`，通过 Steam Workshop 规则 1–5 PE 元数据自检）；单人按角色自动加载 `models\<CHARACTER>.snm`，多人联机按人数优先路由 `models\COOP_2P.snm` → `models\COOP.snm` → 角色专精 `.snm`；提供可自由拖动、自动记忆位置与透明度的跟随游戏语言（10 种）的自适应 HUD（分段模式切换、KPI 卡片、带概率条可点击执行的 Top-5 推荐列表、仅本地席位的分级悬浮角标），内置单人/多人 Save & Load 重载韧性（`SaveLoadGuard`）、非战斗防循环（`SpireNetCycleGuard`）与联机协同让先（`CoopYieldGuard`）。
- **上游版本追踪与发布**：GitHub Actions 每周对照 `schemas/spirenet/upstream_release.json` 检查 `YuuLuo/spirenet` 新版本；`v*` tag 触发发版 CI/CD，多人模型包在本机运行 `scripts/check_spirenet_and_release.py` 发布。

## 目录结构

```text
.
├── src/
│   ├── Sts2Rl.Inference/      # 纯 .NET 9 SIMD SpireNet (.snm) 推理引擎与玩家端护栏（SpireNetCycleGuard / CoopYieldGuard / SaveLoadGuard / CharacterModelResolver / HudPreferences）
│   ├── Sts2Rl.SpireObs/       # MIT 许可 SpireHost.Obs 公平观测编码与实时界面扫描/执行适配层（支持单人 + 联机队友状态/投票与本地角标过滤，零 System.IO/Win32）
│   ├── Sts2Rl.PlayerMod/      # 玩家端 Mod（Sts2AiAutoPlay：可拖动多语言 HUD、热键、Advisor/AutoPlay 调度与 Steam Workshop 文案）
│   ├── Sts2Rl.WorkshopI18n/   # Steamworks ISteamUGC 多语言创意工坊文案同步工具
│   └── Sts2Rl.PeAudit/        # 打包时使用的 Workshop 规则 1–5 PE 元数据检查
├── python/
│   ├── sts2_rl/               # SpireNet .snm 导出、多人合作微调/自动驾驶、6 专精配对评估、TensorBoard 桥接、Steam 状态与种子域隔离
│   └── tests/                 # Python 单元测试（种子域隔离、PyTorch ↔ 纯 .NET 9 数值对齐 parity 测试）
├── tests/
│   └── Sts2Rl.Tests/          # C# 单元测试与 --infer-snm 跨端对齐执行器
├── schemas/
│   ├── seed_domains_v1.json   # 训练 / 评估种子域物理隔离契约
│   └── spirenet/              # SpireNet 词表、英文公平本地化表与上游版本追踪清单
├── third_party/
│   └── spirenet/              # MIT 许可 SpireHost 无头宿主与 spire.train 异步 PPO 栈
├── scripts/
│   ├── package_player_mod.py  # 一键编译 Mod、导出单人/多人 .snm 模型、生成安装包并执行 Workshop PE 自检
│   ├── release.py             # SemVer 版本号更新、同步工坊 changeNote、打 v* tag 并可选推送/上传 Mod ZIP
│   ├── check_spirenet_and_release.py # 上游 SpireNet 检查（GitHub Actions 每周运行）与手动多人模型发布
│   ├── sync_workshop_i18n.py  # 按 Steam API 语言逐个同步创意工坊 10 国语言标题与描述
│   └── release_common.py      # 路径、子进程与 Windows/WSL 公共辅助
├── .github/workflows/
│   ├── ci.yml                 # main 推送/PR 自动运行纯 .NET 9 测试、种子域测试与清单校验
│   ├── release.yml            # v* tag 触发自动校验版本一致性、跑测试并发布双语 GitHub Release
│   └── upstream-check.yml     # 每周检查 SpireNet 上游新版本（发现后开 issue）
├── CHANGELOG.md               # 面向玩家（中英双语工坊评论/ChangeNote）与开发者的统一更新日志
└── docs/
    ├── GUIDE.md               # 面向玩家与开发者的上手指南
    └── SPIRENET_COOP.md       # SpireNet 19M 多人合作微调、自动驾驶与基准评估指南
```

## 环境要求

- **操作系统**：Windows 11 或 WSL2；打包与发布脚本为跨平台 Python（创意工坊上传需要 Windows 端，WSL 下自动调用）
- **.NET SDK**：`9.0.321`（由 `global.json` 锁定）
- **Python**：`3.12`（推荐使用 `.venv` 虚拟环境；仅训练/导出模型需要，玩家游玩 Mod 无需 Python）
- **GPU / PyTorch**：支持 CUDA 的 NVIDIA GPU（如 `cu128` 索引安装 `torch`，仅多人微调需要）
- **游戏**：本地已安装 Steam 版 *Slay the Spire 2* 的 `public-beta` 分支，`v0.115.0` 及以上（不支持正式版；Mod 依赖该版本新增的 `extra_dlls` 清单字段与 `ModStorage`）

## 快速开始

### 1. 初始化 Python 环境（仅开发 / 多人训练 / 导出模型需要）

```powershell
py -3.12 -m venv .venv
$env:PYTHONUTF8 = "1"
$env:PYTHONIOENCODING = "utf-8"
& .\.venv\Scripts\python.exe -m pip install --upgrade pip
& .\.venv\Scripts\python.exe -m pip install torch --index-url https://download.pytorch.org/whl/cu128
& .\.venv\Scripts\python.exe -m pip install numpy pytest tensorboard
```

### 2. 运行测试

```bash
# 先激活 .venv；Windows 下建议设置 PYTHONUTF8=1
# Python 测试（种子域隔离 + 全 6 角色单人 & 多人 PyTorch ↔ 纯 .NET 9 SIMD 数值对齐）
cd python && python -m pytest -q && cd ..

# C# 单元测试
dotnet run --project tests/Sts2Rl.Tests/Sts2Rl.Tests.csproj --configuration Release
```

### 3. 打包玩家端 Mod（`Sts2AiAutoPlay`）

```bash
python scripts/package_player_mod.py
# 如需指定自定义单人或多人权重：
python scripts/package_player_mod.py --spirenet-dir .tools/spirenet-weights/v2.2 --coop-checkpoint <path/to/best_coop_4p_a10.pt>
```

### 版本管理与 CI/CD 自动发布（Tag 触发）

仓库采用双轨 tag 策略：
- **Mod 功能/代码发版（SemVer）**：使用 `vX.Y.Z` tag（与 [Sts2AiAutoPlay.json](./src/Sts2Rl.PlayerMod/Sts2AiAutoPlay.json) 的 `version` 严格一致）。推送 `v*` tag 后会自动触发 [release.yml](./.github/workflows/release.yml) 校验版本、运行纯 .NET 9 与种子域测试，并从 [CHANGELOG.md](./CHANGELOG.md)（含可直接复制到 Steam 创意工坊评论区的通俗中英双语摘要）自动生成 GitHub Release。
- **多人模型包**（手动发布）：使用 [check_spirenet_and_release.py](./scripts/check_spirenet_and_release.py) 的 `coop-models-YYYYMMDD-HHmm` tag。

```bash
# 预览版本变更（不改文件、不推送）
python scripts/release.py --version 0.2.0 --dry-run

# 一键更新版本号、同步工坊 changeNote、打 tag、推送触发 GitHub Release，并默认执行本地打包上传完整 Mod ZIP、上传创意工坊与同步 10 国语言文案（可用 --no-package-upload / --no-workshop / --no-i18n 按需跳过）
python scripts/release.py --version 0.2.0 --change-note "中文摘要 / English summary" --push
# 自动从 PATH 或 .tools/sts2-mod-uploader/ 查找 ModUploader.exe，也可手动指定 --mod-uploader
```

> 说明：因 `sts2.dll`、`GodotSharp.dll` 与本地模型权重不纳入 Git 仓库，GitHub Actions 托管 runner（[ci.yml](./.github/workflows/ci.yml) / [release.yml](./.github/workflows/release.yml)）负责纯 .NET 9 推理测试、种子域测试、清单校验与 Release 说明发布；完整可安装 ZIP 由本地 `scripts/release.py` 上传。

打包产物同时输出至两处：
- 本地一键安装包：`dist\Sts2AiAutoPlay\`（运行其中的 `Install_Sts2AiAutoPlay.bat` 即可安装到游戏目录，玩家下载即用）
- Steam Workshop 纯净工作区：`dist\Sts2AiAutoPlay_Workshop\`（内置规则 1–5 PE 元数据自检，可直接执行 `ModUploader.exe upload -w dist\Sts2AiAutoPlay_Workshop` 与 `ModUploader.exe status -w dist\Sts2AiAutoPlay_Workshop`）
- 多语言创意工坊文案同步：仓库内置 10 种 Steam 语言文案（[workshop/i18n/](src/Sts2Rl.PlayerMod/workshop/i18n/)），上传主包后运行 `python scripts/sync_workshop_i18n.py`（支持 `--dry-run` 校验与 `--languages schinese,english` 筛选）

游戏内热键与 HUD 交互：
- `F7`：单步执行当前 AI 最优动作（也可在 HUD 中点击 `Step [F7]` 或直接点击 Top-5 推荐列表中的任意动作立即执行）
- `F8`：切换模式（`OFF` / `ADVISOR` / `AUTO COMBAT` / `AUTO FULL RUN`，HUD 顶部提供一键直达分段切换条；点击标题栏的模式标签也可循环切换，右键反向）
- `F9`：切换自动操作速度（`0.10s` / `0.25s` / `0.45s` / `0.80s` / `1.50s` / `2.50s`，HUD 速度按钮支持左键下一档、右键上一档并自动记忆）
- `F10`：折叠 / 展开 AI HUD 面板（拖动标题栏可自由移动并经由官方 `ModStorage` 自动保存位置与偏好，双击标题栏复位至右上角；支持透明度切换、`Tags` 悬浮角标开关，以及只显示排名第一推荐操作的 `精简` 模式；防呆保护始终开启）
- 自动模型路由：单人优先加载 `models\<CHARACTER>.snm`（6 角色 SpireNet 专精权重）；多人联机按人数优先路由 `models\COOP_2P.snm` → 通用 `models\COOP.snm` → 角色专精 `.snm`（以 `TEAM` 视角编码队友可见手牌/牌堆/状态/投票，仅控制本地席位并过滤本地悬浮角标）

### 4. 启动多人合作微调（Co-op RL）

详见 [docs/SPIRENET_COOP.md](./docs/SPIRENET_COOP.md)：

```bash
# 激活 .venv 后在 python/ 目录运行
cd python

# 混合 2P / 3P / 4P A10 自动驾驶微调（产出 COOP.snm）
python -m sts2_rl.spirenet_coop_autopilot --run-name spirenet_coop_a10_all6 --profile full

# 纯 2P A10 专用自动驾驶微调（产出 COOP_2P.snm）
python -m sts2_rl.spirenet_coop_autopilot --run-name spirenet_coop_2p_a10_all6 --profile full_2p --party-mode 2p
```

## 致谢与开源署名 / Credits

- **SpireNet & spire-advisor (`YuuLuo`, MIT License)**：本仓库纯 .NET 9 推理引擎所支持的 `.snm` 模型架构、6 角色专精预训练权重、`Sts2Rl.SpireObs` 公平观测编码层及 `third_party/spirenet` 无头训练宿主衍生自 [YuuLuo/spirenet](https://github.com/YuuLuo/spirenet) 与 [YuuLuo/spire-advisor](https://github.com/YuuLuo/spire-advisor)（MIT License, Copyright (c) 2026 YuuLuo）。完整开源声明见 [THIRD_PARTY_NOTICES.md](./THIRD_PARTY_NOTICES.md)。

## 许可协议 / License

Copyright (C) 2026 Hengsheng Li。本项目是自由软件，按 [GNU 通用公共许可证 v3.0 或更高版本](./LICENSE)（`GPL-3.0-or-later`）发布，不提供任何担保。

GPL 不覆盖第三方内容：SpireNet / spire-advisor 的代码与权重仍按 MIT 协议授权（见 [THIRD_PARTY_NOTICES.md](./THIRD_PARTY_NOTICES.md)）；`schemas/spirenet/vocab.json`、`fair-localization-eng.json` 等游戏数据归《杀戮尖塔 2》权利人所有。

## 延伸文档

- 面向玩家与开发者的上手指南：[docs/GUIDE.md](./docs/GUIDE.md)
- SpireNet 19M 多人合作微调、自动驾驶与基准评估：[docs/SPIRENET_COOP.md](./docs/SPIRENET_COOP.md)
- AI 编程代理指引：[AGENTS.md](./AGENTS.md)
