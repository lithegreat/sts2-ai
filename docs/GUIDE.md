# 《杀戮尖塔 2》SpireNet AI 助手上手指南

这份文档面向**人类读者**（想在游戏里体验 AI 助手的玩家，或想做 Mod 二次开发的开发者），讲清楚这套系统的定位、工作原理以及上手步骤。

---

## 一、这个项目是什么？

`sts2-ai` 是《杀戮尖塔 2》的游戏内 AI 助手 / 自动游玩 Mod（`Sts2AiAutoPlay`）：

- **单人模式**：直接内置 MIT 许可 **SpireNet v2.2 全 6 角色专精模型**（导出为纯 .NET 9 `.snm` 权重，A10 综合胜率 91.83%），安装即用。
- **多人联机模式**：自动切换至 **2P / 3P / 4P 多人合作** `.snm` 模型，只操作本地玩家席位，同时理解队友的可见手牌、状态、地图/事件/宝箱投票与营火互助，内置联机让先与读档重载韧性。
- **零外部依赖**：纯托管 .NET 9 SIMD 本地推理，**不需要安装 Python、PyTorch、CUDA 或任何原生 DLL**。

多人合作模型在独立仓库 [sts2-ai-research](https://github.com/lithegreat/sts2-ai-research) 训练。

---

## 二、整体工作原理

```text
【单人】
  上游 SpireNet 6 角色专精权重 (.pt)
        │  export_spirenet.py (int8/FP16 导出 + PyTorch ↔ .NET 9 数值对齐测试)
        ▼
  models/<CHARACTER>.snm ──► Sts2AiAutoPlay（纯 .NET 9 SIMD 本地推理）

【多人】
  sts2-ai-research 训练 ──► 本地模型库 ──► release.py（确认 + lock + parity）──► models/COOP.snm / COOP_2P.snm
        └──► 玩家进联机时按人数自动切换，仅操作本地席位并支持队友让先（CoopYieldGuard）
```

---

## 三、核心设计原则

### 1. 严格 POMDP（绝不作弊的公平 AI）
通过 `Sts2Rl.SpireObs` 仅读取玩家肉眼可见的牌面、血量、敌人意图、公开抽牌堆多重集、地图与队友可见状态/投票。绝不偷看随机数种子、抽牌顺序、未揭示事件或未来掉落。

### 2. 纯 .NET 9 SIMD 推理（零依赖分发）
游玩不需要 Python 或显卡。`Sts2Rl.Inference` 用纯托管 C# 完整实现了与 PyTorch 数值对齐的 SpireNet 推理引擎（`.snm`），打包产物仅含 3 个托管 DLL 与模型文件，通过 Steam Workshop 规则 1–5 PE 自检。游戏内为控制功耗，画面内容与禁用动作不变时复用上一次预测（`SpireNetPredictionCache`），单次推理最多 4 个线程（自检禁止读取 `Environment.ProcessorCount`，故为固定值）。

---

## 四、上手教程

### 场景 A：我想在游戏里直接体验 AI 助手 / 自动游玩

面向普通玩家的完整图文教程、快捷键说明、面板/角标图解、选牌收益计算、联机让先与常见排障**统一维护在唯一数据源 [`site/docs/`](../site/docs/)**：

- **在线阅读（GitHub Pages）**：<https://lithegreat.github.io/sts2-ai/>
- **本地实时预览**：`.venv/bin/mkdocs serve`（配置见 [mkdocs.yml](../mkdocs.yml)）

> **开发测试打包速览**：若你从源码本地打包测试，在仓库根目录运行 `python scripts/package_player_mod.py`（加 `--debug` 可输出主线程耗时与等待原因到 `godot.log`；前提见 [RELEASE.md](./RELEASE.md)）。脚本会自动编译 `Sts2AiAutoPlay`、导出 `.snm` 模型并在 `dist\Sts2AiAutoPlay\` 与 `dist\Sts2AiAutoPlay_Workshop\` 生成安装包与 PE 自检通过的工坊工作区。
>
> **实现细节索引**：
> - 画面/HUD：双风格主题（`HudPreferences` / `HudTheme`）、10 国语言 `src/Sts2Rl.PlayerMod/i18n/<语言代码>.json`、手绘金圈 `InkFrame`、目标标记 `SpireUiAnchors`。
> - 护栏与路由：`SpireNetCycleGuard`、`SaveLoadGuard`、`CoopYieldGuard`（10s 可跳过）、`ActionQueueActivityClassifier`；单人加载 `models\<CHARACTER>.snm`，联机按 `COOP_2P.snm` → `COOP.snm` → 专精 `.snm` 路由。
> - 非战斗预估精度：无界面模拟（单人 A10，30 局约 800 个选择点）中预测与实际相差 ≤0.1 pp 的比例为选牌 92%、升级 99%、删牌 100%。

---

### 场景 B：我想做 Mod 二次开发

需要 Windows 11 或 WSL2、.NET 9 SDK（`9.0.321`，仓库内 `global.json` 已锁定）与 Python 3.12。

安装依赖（[uv](https://docs.astral.sh/uv/) 按 `uv.lock` 创建仓库根目录的 `.venv`，含 CPU 版 PyTorch）：

```bash
uv sync
```

依赖声明在 [python/pyproject.toml](../python/pyproject.toml)（开发与文档工具在根目录 `pyproject.toml`），修改后运行 `uv lock` 并提交 `uv.lock`。Windows 下建议设置 `PYTHONUTF8=1`。

```bash
# 先激活 .venv
cd python && python -m pytest -q && cd ..
dotnet run --project tests/Sts2Rl.Tests/Sts2Rl.Tests.csproj --configuration Release
```

打包与发布命令见 [RELEASE.md](./RELEASE.md)。

---

## 五、常见问题（FAQ）

**Q：多人联机时开 Mod 会出问题吗？**  
不会。`Sts2AiAutoPlay` 仅操作本地玩家席位，通过游戏官方联机同步机制提交出牌与投票，并在联机读档重同步时自动清空旧缓存进入宽限期。

---

## 六、延伸阅读

- 文档总索引：[docs/README.md](./README.md)
- 架构与仓库目录总览：[ARCHITECTURE.md](./ARCHITECTURE.md)
- 打包与发布指南（本地打包 / GitHub Release / 创意工坊）：[RELEASE.md](./RELEASE.md)
- 多人合作训练：[sts2-ai-research](https://github.com/lithegreat/sts2-ai-research)
- AI 编程代理开发指引：[AGENTS.md](../AGENTS.md)
