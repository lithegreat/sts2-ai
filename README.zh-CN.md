[English](./README.md) | **简体中文**

# 《杀戮尖塔 2》AI 助手与多人合作训练（`sts2-rl`）

[![Steam 创意工坊订阅](https://img.shields.io/steam/subscriptions/3858623880?style=flat-square&logo=steam&label=subscribers)](https://steamcommunity.com/sharedfiles/filedetails/?id=3858623880)
[![Steam 创意工坊收藏](https://img.shields.io/steam/favorites/3858623880?style=flat-square&logo=steam&label=favorites)](https://steamcommunity.com/sharedfiles/filedetails/?id=3858623880)
[![Steam 创意工坊浏览](https://img.shields.io/steam/views/3858623880?style=flat-square&logo=steam&label=views)](https://steamcommunity.com/sharedfiles/filedetails/?id=3858623880)

面向 **《杀戮尖塔 2》（Slay the Spire 2）** 的游戏内 **AI 军师 / 自动游玩 Mod（`Sts2AiAutoPlay`）** 与开源 **多人合作 AI 训练管线**。

## 核心亮点

- **单人全 6 角色开箱即用**：内置 SpireNet `v2.2` 全 6 角色模型（进阶 10 综合胜率约 92%，涵盖故障机器人、静默猎手、摄政王、死灵契师、铁甲战士、愚者）。
- **多人联机合作（2P / 3P / 4P）**：进联机自动切到多人模型，能看懂队友可见手牌、状态与投票，只操作你自己的席位，并在队友有更优先的铺垫动作时短暂让先。
- **玩家零配置**：全部直接在游戏内本地运行，无需安装 Python 或额外插件；自带可拖动 10 国语言面板（支持游戏画风“尖塔”与原版“经典”双主题实时切换）、精简模式、手牌/按钮悬浮推荐角标与读档防误触保护。
- **绝对公平不作弊**：只读取屏幕上肉眼可见的信息，不偷看随机数、抽牌顺序、未揭示事件或未来掉落。
- **开源多人训练与实时网页监控**：提供无人值守多人训练、严格盲测选模，以及兼容 2P / 3P / 4P 的实时中文网页作战大屏。

## 玩家上手

- **游戏版本要求**：Steam 版《杀戮尖塔 2》需切换至 **`public-beta` 分支（`v0.115.0` 及以上）**。
- **游戏模式**：目前只支持标准模式。在每日挑战、恐惧、极速与自定模式中，面板会提示建议可能不可靠。
- **安装方式**：直接前往 [Steam 创意工坊订阅](https://steamcommunity.com/sharedfiles/filedetails/?id=3858623880)，或下载发布包运行 `Install_Sts2AiAutoPlay.bat`。
- **实机演示**：[杀戮尖塔2 多人联机AI模组 演示 - Boss战（B站）](https://www.bilibili.com/video/BV1bH2nzrEWs/)
- **常用热键**：
  - `F7`：立刻执行当前排名第一的推荐操作（也可以直接点击面板中的任意推荐项）
  - `F8`：切换模式（`暂停` / `军师提示` / `自动战斗` / `全程托管`）
  - `F9`：切换自动出牌速度（`0.10s` – `2.50s`）
  - `F10`：折叠 / 展开面板（按住标题栏拖动，双击复位）

完整安装、面板说明与常见问答见 **[在线玩家教程（GitHub Pages）](https://lithegreat.github.io/sts2-ai/)**（MkDocs 源文档：[`site/docs/`](site/docs/)）或 **[docs/GUIDE.md](./docs/GUIDE.md)**。

## 开发者与训练快速入口

开发环境需 Windows 11 或 WSL2、`.NET 9 SDK`（见 `global.json`）、Python 3.12（`.venv`），训练多人模型需 NVIDIA 显卡。

```bash
# 运行测试
cd python && python -m pytest -q && cd ..
dotnet run --project tests/Sts2Rl.Tests/Sts2Rl.Tests.csproj --configuration Release

# 打包玩家端 Mod
python scripts/package_player_mod.py

# 启动实时中文训练作战大屏（浏览器打开 http://127.0.0.1:8765/）
PYTHONPATH=python .venv/bin/python -m sts2_rl.coop_monitor --port 8765

# 联机胜率输出头重训监控（http://127.0.0.1:8766/，见 docs/SPIRENET_COOP.md）
PYTHONPATH=python .venv/bin/python -m sts2_rl.coop_outcome_monitor
```

## 文档导航

完整分类索引请见 **[docs/README.md](./docs/README.md)**：

- **玩家与开发上手指南**：[docs/GUIDE.md](./docs/GUIDE.md)
- **架构与仓库目录总览**：[docs/ARCHITECTURE.md](./docs/ARCHITECTURE.md)
- **多人合作训练与评估指南**：[docs/SPIRENET_COOP.md](./docs/SPIRENET_COOP.md)
- **实时训练作战大屏与监控**：[docs/MONITORING.md](./docs/MONITORING.md)
- **打包与发布指南**：[docs/RELEASE.md](./docs/RELEASE.md)
- **AI 编程代理指引**：[AGENTS.md](./AGENTS.md)

## 致谢与许可协议

- **SpireNet & spire-advisor（`YuuLuo`，MIT 协议）**：单人模型权重来自 [YuuLuo/spirenet](https://github.com/YuuLuo/spirenet)；公平观测编码层、.NET 推理引擎与无头训练宿主衍生自它和 [YuuLuo/spire-advisor](https://github.com/YuuLuo/spire-advisor)，完整声明见 [THIRD_PARTY_NOTICES.md](./THIRD_PARTY_NOTICES.md)。
- **SpireNet-Universal（`plebrother`，MIT 协议）**：内置多人合作模型由本项目在 [plebrother/spirenet-universal](https://github.com/plebrother/spirenet-universal) 基础上继续微调；基础权重版本固定在 [schemas/spirenet/universal_release.json](./schemas/spirenet/universal_release.json)，没有发布本地微调模型时直接使用。
- **许可协议**：Copyright (C) 2026 Hengsheng Li，按 [GPL-3.0-or-later](./LICENSE) 开源（第三方 SpireNet 组件保留 MIT 协议，游戏数据归《杀戮尖塔 2》权利人所有）。
