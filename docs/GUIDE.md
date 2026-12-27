# 《杀戮尖塔 2》SpireNet AI 助手与多人合作训练上手指南

这份文档面向**人类读者**（无论你是想在游戏里直接体验 AI 助手的玩家，还是想基于 SpireNet 继续训练多人联机合作模型的开发者），讲清楚这套系统的定位、工作原理以及上手步骤。

---

## 一、这个项目是什么？

`sts2-rl` 围绕两个明确目标构建：

1. **玩家下载即用的游戏内 AI 助手 / 自动游玩 Mod（`Sts2AiAutoPlay`）**：
   - **单人模式**：直接内置 MIT 许可 **SpireNet v2.2 全 6 角色专精模型**（导出为纯 .NET 9 `.snm` 权重，A10 综合胜率 91.83%），安装即用。
   - **多人联机模式**：自动切换至 **2P / 3P / 4P 多人合作** `.snm` 模型（`COOP.snm`，内置 SpireNet-Universal），只操作本地玩家席位，同时理解队友的可见手牌、状态、地图/事件/宝箱投票与营火互助，内置联机让先与读档重载韧性。
   - **零外部依赖**：纯托管 .NET 9 SIMD 本地推理，**不需要安装 Python、PyTorch、CUDA 或任何原生 DLL**。
2. **基于 SpireNet 的多人合作（Co-op）强化学习微调管线**：
   - 放弃在本地从零重训单人模型的重复工作，直接以 SpireNet 强模型为起点，依托 `third_party/spirenet` 高速无头宿主与异步 PPO 栈微调 **2P / 3P / 4P 全 6 角色 A10 多人策略**，通过严格盲测评估后再导出部署给玩家 Mod。

---

## 二、整体工作原理

```text
【单人游玩（开箱即用）】
  上游 SpireNet 6 角色专精权重 (.pt)
        │  export_spirenet.py (int8/FP16 导出 + PyTorch ↔ .NET 9 数值对齐测试)
        ▼
  models/<CHARACTER>.snm ──► Sts2AiAutoPlay（纯 .NET 9 SIMD 本地推理）

【多人合作训练与游玩】
  SpireNet 预训练权重 ──► spirenet_coop_finetune.py / spirenet_coop_autopilot.py
        │  ① 复用 third_party/spirenet 高速无头宿主 + 异步 PPO（Named Pipe + 双 CUDA Graphs）
        │  ② 4 阶段课程自动调节 2P / 3P / 4P 阵容权重，在独立评估种子域（>= 0x80000000）执行盲测
        ▼
  达标 checkpoint ──► coop_gate（artifacts/coop_release.json）──► export_spirenet.py ──► models/COOP.snm / models/COOP_2P.snm
        └──► 玩家进联机时按人数自动切换，仅操作本地席位并支持队友让先（CoopYieldGuard）
```

---

## 三、核心设计原则

### 1. 严格 POMDP（绝不作弊的公平 AI）
通过 `Sts2Rl.SpireObs` 仅读取玩家肉眼可见的牌面、血量、敌人意图、公开抽牌堆多重集、地图与队友可见状态/投票。绝不偷看随机数种子、抽牌顺序、未揭示事件或未来掉落。

### 2. 纯 .NET 9 SIMD 推理（零依赖分发）
训练需要 Python 与 NVIDIA GPU，但游玩不需要。`Sts2Rl.Inference` 用纯托管 C# 完整实现了与 PyTorch 数值对齐的 SpireNet 推理引擎（`.snm`），打包产物仅含 3 个托管 DLL 与模型文件，通过 Steam Workshop 规则 1–5 PE 自检。游戏内为控制功耗，画面内容与禁用动作不变时复用上一次预测（`SpireNetPredictionCache`），单次推理最多 4 个线程（自检禁止读取 `Environment.ProcessorCount`，故为固定值）。

### 3. 训练 / 评估种子域物理隔离
训练种子 `[0, 0x7FFFFFFF]` 与评估种子 `[0x80000000, 0xFFFFFFFF]` 在底层按最高位物理隔离（`schemas/seed_domains_v1.json` / `python/sts2_rl/seeds.py`），保证多人盲测胜率真实可靠。SpireNet 合作管线的游戏种子是字符串，由评估域种子初始化的独立随机流生成，属于概率隔离（撞种概率可忽略），见 [SPIRENET_COOP.md](./SPIRENET_COOP.md)。

---

## 四、保姆级上手教程

### 场景 A：我想在游戏里直接体验 AI 助手 / 自动游玩

面向普通玩家的完整图文教程、快捷键说明、面板/角标图解、选牌收益计算、联机让先与常见排障**统一维护在唯一数据源 [`site/docs/`](../site/docs/)**：

- **在线阅读（GitHub Pages）**：<https://lithegreat.github.io/sts2-ai/>
- **本地实时预览**：`.venv/bin/mkdocs serve`（配置见 [mkdocs.yml](../mkdocs.yml)）

> **开发测试打包速览**：若你从源码本地打包测试，在仓库根目录运行 `python scripts/package_player_mod.py`（加 `--debug` 可输出主线程耗时与等待原因到 `godot.log`；需先执行 `git submodule update --init third_party/spirenet-universal`）。脚本会自动编译 `Sts2AiAutoPlay`、导出 `.snm` 模型并在 `dist\Sts2AiAutoPlay\` 与 `dist\Sts2AiAutoPlay_Workshop\` 生成安装包与 PE 自检通过的工坊工作区。
>
> **实现细节索引**：
> - 画面/HUD：双风格主题（`HudPreferences` / `HudTheme`）、10 国语言 `src/Sts2Rl.PlayerMod/i18n/<语言代码>.json`、手绘金圈 `InkFrame`、目标标记 `SpireUiAnchors`。
> - 护栏与路由：`SpireNetCycleGuard`、`SaveLoadGuard`、`CoopYieldGuard`（10s 可跳过）、`ActionQueueActivityClassifier`；单人加载 `models\<CHARACTER>.snm`，联机按 `COOP_2P.snm` → `COOP.snm` → 专精 `.snm` 路由。
> - 非战斗预估精度：无界面模拟（单人 A10，30 局约 800 个选择点）中预测与实际相差 ≤0.1 pp 的比例为选牌 92%、升级 99%、删牌 100%；联机方向检查见 [SPIRENET_COOP.md](./SPIRENET_COOP.md) 第七节。

---

### 场景 B：我想继续训练多人合作模型或做二次开发

#### 第 1 步：准备环境
确保本机已安装：
- Windows 11 或 WSL2
- .NET 9 SDK（`9.0.321`，仓库内 `global.json` 已锁定）
- Python 3.12 与支持 CUDA 的 NVIDIA 显卡

创建虚拟环境并安装依赖：

```powershell
py -3.12 -m venv .venv
$env:PYTHONUTF8 = "1"
$env:PYTHONIOENCODING = "utf-8"
& .\.venv\Scripts\python.exe -m pip install --upgrade pip
& .\.venv\Scripts\python.exe -m pip install torch --index-url https://download.pytorch.org/whl/cu128
& .\.venv\Scripts\python.exe -m pip install numpy pytest tensorboard
```

#### 第 2 步：运行测试，确认环境健康

```bash
# 先激活 .venv；Windows 下建议设置 PYTHONUTF8=1
# 1. Python 单元测试（种子域隔离 + 全 6 角色单人 & 多人 PyTorch ↔ 纯 .NET 9 数值对齐）
cd python && python -m pytest -q && cd ..

# 2. C# 单元测试
dotnet run --project tests/Sts2Rl.Tests/Sts2Rl.Tests.csproj --configuration Release
```

#### 第 3 步：启动 SpireNet 19M 多人合作微调与自动驾驶

详细参数与课程说明见 [SPIRENET_COOP.md](./SPIRENET_COOP.md)：

```bash
# 激活 .venv 后在 python/ 目录运行
cd python

# 混合 2P / 3P / 4P A10 无人值守自动驾驶（刷新最佳时导出 best_COOP.snm 到运行目录并更新发布清单）
python -m sts2_rl.spirenet_coop_autopilot --run-name spirenet_coop_a10_all6 --profile full

# 纯 2P A10 专用自动驾驶（导出 best_COOP_2P.snm）
python -m sts2_rl.spirenet_coop_autopilot --run-name spirenet_coop_2p_a10_all6 --profile full_2p --party-mode 2p
```

WSL2 RTX 5070 2P 高吞吐档位（76 环境 Linux `epoll` + 1 核低抖动宿主 + 零磁盘内存权重同步；需先将 `.wslconfig` memory 设为 28GB，并在计划重启 WSL 后恢复训练），在 WSL 的 bash 中于仓库根目录执行：

```bash
# 推荐：统一多人模型（2P/3P/4P → 单一 COOP.snm，站在 SpireNet-Universal 上续训：60% 2P / 12.5% 3P / 12.5% 4P 纯 PPO + 15% 单人 v2.2 六教师 solo-only 策略+价值蒸馏 + 3P≥88%/4P≥92% 不退化门控 + 400 局联合盲测）
PYTHONPATH=python .venv/bin/python -m sts2_rl.spirenet_coop_autopilot --run-name spirenet_coop_universal_a10_all6 --profile full_universal_wsl --party-mode mixed --eval-device cuda --eval-pause-trainer --eval-games 400 --eval-stage1-games 150 --target-win-rate 0.88

# 旧 v2.2 路线（从既有 2P run 恢复）
PYTHONPATH=python .venv/bin/python -m sts2_rl.spirenet_coop_autopilot --run-name spirenet_coop_2p_v22_a10_all6 --profile full_2p_wsl --party-mode 2p --eval-device cuda --eval-pause-trainer --eval-games 600 --eval-stage1-games 200 --target-win-rate 0.5
```

```bash
# 启动面向人类的实时中文 Web 作战大屏（兼容 2P / 3P / 4P / 混合训练，浏览器打开 http://127.0.0.1:8765/）
PYTHONPATH=python .venv/bin/python -m sts2_rl.coop_monitor --port 8765

# 6 专精与合作模型的 2P A10 配对盲测（需独占 GPU；在 python/ 目录运行）
python -m sts2_rl.eval_coop_vs_specialists --party-mode 2p --games 200 --workers 48 --coop-ckpt <path/to/latest.pt>
```

#### 第 4 步：打包发布与上游模型检查

完整的打包与发布命令（**只本地打包** / **只上传 GitHub** / **只上传创意工坊** / **一键全量发布**）见独立文档 [RELEASE.md](./RELEASE.md)。常用速览：

```bash
# 一键重新打包玩家端 Mod 与 Workshop 工作区
python scripts/package_player_mod.py

# 手动发布本地达标的多人模型（先用 --dry-run 预览）；上游新版本由 GitHub Actions 每周检查
python scripts/check_spirenet_and_release.py --dry-run
```

---

## 五、常见问题（FAQ）

**Q1：训练会弄乱我的 Steam 个人存档吗？**  
不会。无头训练运行在隔离目录中，不会向游戏原始安装目录或个人 Steam 存档写入任何内容。

**Q2：多人联机时开 Mod 会出问题吗？**  
不会。`Sts2AiAutoPlay` 仅操作本地玩家席位，通过游戏官方联机同步机制提交出牌与投票，并在联机读档重同步时自动清空旧缓存进入宽限期。

**Q3：为什么评估种子和训练种子要分开？**  
项目在底层把 32 位种子空间按最高位一分为二（训练 `[0, 0x7FFFFFFF]`，评估 `[0x80000000, 0xFFFFFFFF]`），保证盲测胜率真实反映泛化能力而非过拟合记忆。

---

## 六、延伸阅读

- 文档总索引：[docs/README.md](./README.md)
- 架构与仓库目录总览：[ARCHITECTURE.md](./ARCHITECTURE.md)
- 实时训练作战大屏与监控指南：[MONITORING.md](./MONITORING.md)
- 打包与发布指南（本地打包 / GitHub Release / 创意工坊）：[RELEASE.md](./RELEASE.md)
- SpireNet 19M 多人合作微调、自动驾驶与基准评估：[SPIRENET_COOP.md](./SPIRENET_COOP.md)
- AI 编程代理开发指引：[AGENTS.md](../AGENTS.md)
