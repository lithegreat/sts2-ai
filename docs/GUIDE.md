# 《杀戮尖塔 2》SpireNet AI 助手与多人合作训练上手指南

这份文档面向**人类读者**（无论你是想在游戏里直接体验 AI 助手的玩家，还是想基于 SpireNet 继续训练多人联机合作模型的开发者），讲清楚这套系统的定位、工作原理以及上手步骤。

---

## 一、这个项目是什么？

`sts2-rl` 围绕两个明确目标构建：

1. **玩家下载即用的游戏内 AI 助手 / 自动游玩 Mod（`Sts2AiAutoPlay`）**：
   - **单人模式**：直接内置 MIT 许可 **SpireNet v2.2 全 6 角色专精模型**（导出为纯 .NET 9 `.snm` 权重，A10 综合胜率 91.83%），安装即用。
   - **多人联机模式**：自动切换至专门针对 **2P / 3P / 4P 多人合作**微调的 `.snm` 模型（`COOP_2P.snm` / `COOP.snm`），只操作本地玩家席位，同时理解队友的可见手牌、状态、地图/事件/宝箱投票与营火互助，内置联机让先与读档重载韧性。
   - **零外部依赖**：纯托管 .NET 9 SIMD 本地推理，**不需要安装 Python、PyTorch、CUDA 或任何原生 DLL**。
2. **基于 SpireNet 的多人合作（Co-op）强化学习微调管线**：
   - 放弃在本地从零重训单人模型的重复工作，直接以 SpireNet 强模型为起点，依托 `third_party/spirenet` 高速无头宿主与异步 PPO 栈微调 **2P / 3P / 4P 全 6 角色 A10 多人策略**，通过严格盲测评估后再导出部署给玩家 Mod。

---

## 二、整体工作原理

```text
【单人游玩（开箱即用）】
  上游 SpireNet 6 角色专精权重 (.pt)
        │  export_spirenet.py (FP16 导出 + PyTorch ↔ .NET 9 数值对齐测试)
        ▼
  models/<CHARACTER>.snm ──► Sts2AiAutoPlay（纯 .NET 9 SIMD 本地推理）

【多人合作训练与游玩】
  SpireNet 预训练权重 ──► spirenet_coop_finetune.py / spirenet_coop_autopilot.py
        │  ① 复用 third_party/spirenet 高速无头宿主 + 异步 PPO（Named Pipe + 双 CUDA Graphs）
        │  ② 4 阶段课程自动调节 2P / 3P / 4P 阵容权重，在独立评估种子域（>= 0x80000000）执行盲测
        ▼
  达标 checkpoint ──► export_spirenet.py ──► models/COOP.snm / models/COOP_2P.snm
        └──► 玩家进联机时按人数自动切换，仅操作本地席位并支持队友让先（CoopYieldGuard）
```

---

## 三、核心设计原则

### 1. 严格 POMDP（绝不作弊的公平 AI）
通过 `Sts2Rl.SpireObs` 仅读取玩家肉眼可见的牌面、血量、敌人意图、公开抽牌堆多重集、地图与队友可见状态/投票。绝不偷看随机数种子、抽牌顺序、未揭示事件或未来掉落。

### 2. 纯 .NET 9 SIMD 推理（零依赖分发）
训练需要 Python 与 NVIDIA GPU，但游玩不需要。`Sts2Rl.Inference` 用纯托管 C# 完整实现了与 PyTorch 数值对齐的 SpireNet 推理引擎（`.snm`），打包产物仅含 3 个托管 DLL 与模型文件，通过 Steam Workshop 规则 1–5 PE 自检。

### 3. 训练 / 评估种子域物理隔离
训练种子 `[0, 0x7FFFFFFF]` 与评估种子 `[0x80000000, 0xFFFFFFFF]` 在底层按最高位物理隔离（`schemas/seed_domains_v1.json` / `python/sts2_rl/seeds.py`），保证多人盲测胜率真实可靠。SpireNet 合作管线的游戏种子是字符串，由评估域种子初始化的独立随机流生成，属于概率隔离（撞种概率可忽略），见 [SPIRENET_COOP.md](./SPIRENET_COOP.md)。

---

## 四、保姆级上手教程

### 场景 A：我想在游戏里直接体验 AI 助手 / 自动游玩

#### 第 1 步：打包或获取 Mod
如果你从源码打包，在项目根目录 `D:\ss_ai` 打开 PowerShell 7 运行：

```powershell
.\scripts\package_player_mod.ps1 -Dtype fp16
```

脚本会自动完成：编译 `Sts2AiAutoPlay`、导出 6 个单人专精 `.snm` 与达标的多人 `COOP.snm` / `COOP_2P.snm`、在 `dist\Sts2AiAutoPlay\` 生成一键安装脚本，并同步在 `dist\Sts2AiAutoPlay_Workshop\` 构建通过规则 1–5 PE 自检的 Steam Workshop 上传工作区。

#### 第 2 步：安装到游戏
进入 `dist\Sts2AiAutoPlay\`，双击运行 `Install_Sts2AiAutoPlay.bat`。它会自动查找 Steam 下的《杀戮尖塔 2》目录并将 Mod 复制到 `mods\Sts2AiAutoPlay\`（Steam 玩家也可以直接从创意工坊订阅）。

#### 第 3 步：进游戏体验
启动游戏，在设置中启用 Mod。对局中可使用以下热键：

| 热键 | 功能 | 说明 |
|---|---|---|
| `F7` | 单步执行 | 立即让 AI 执行当前最优的 1 步操作（HUD 中也提供 `Step [F7]` 按钮，也可直接点击 Top-5 列表中的任意推荐动作） |
| `F8` | 切换模式 | 在 **OFF（暂停）** / **ADVISOR（军师提示）** / **AUTO COMBAT（自动战斗）** / **AUTO FULL RUN（全程托管）** 之间循环 |
| `F9` | 切换速度 | 调整自动出牌间隔（`0.10s` / `0.25s` / `0.45s` / `0.80s` / `1.50s` / `2.50s`，HUD 按钮支持左/右键切换并自动记忆） |
| `F10` | 折叠面板 | 展开或收起屏幕上的 AI HUD 面板 |

> 小贴士：
> - **可拖动 HUD**：按住面板顶部标题栏可自由拖动到屏幕任意位置（经由官方 `ModStorage` 持久化保存，双击标题栏复位至右上角）；支持透明度调节与 `Tags` 悬浮概率角标开关。
> - **防呆与联机护栏**：默认开启 `Guard` 开关，防止无收益丢弃药水、优先领取免费金币/遗物、拦截非战斗死循环（`SpireNetCycleGuard`）、连续 5 次执行失败自动切回 `ADVISOR` 暂停、支持单人/多人 Save & Load 重载宽限期（`SaveLoadGuard`），以及联机队友先手让先（`CoopYieldGuard`，超时 6.5 秒自动接管或按 `F7` 直接跳过）。
> - **自动模型切换**：单人自动加载 `models\<CHARACTER>.snm`；联机按人数自动优先路由 `models\COOP_2P.snm` → `models\COOP.snm` → 角色专精 `.snm`，且始终只控制本地席位并仅在本地卡牌/按钮上显示悬浮角标。

---

### 场景 B：我想继续训练多人合作模型或做二次开发

#### 第 1 步：准备环境
确保本机已安装：
- Windows 11 + PowerShell 7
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

```powershell
# 1. Python 单元测试（种子域隔离 + 全 6 角色单人 & 多人 PyTorch ↔ 纯 .NET 9 数值对齐）
$env:PYTHONUTF8 = '1'; $env:PYTHONIOENCODING = 'utf-8'
Push-Location python
& 'D:\ss_ai\.venv\Scripts\python.exe' -m pytest -q
Pop-Location

# 2. C# 单元测试
$env:DOTNET_NOLOGO = '1'; $env:DOTNET_CLI_TELEMETRY_OPTOUT = '1'
dotnet run --project 'tests\Sts2Rl.Tests\Sts2Rl.Tests.csproj' --configuration Release
```

#### 第 3 步：启动 SpireNet 19M 多人合作微调与自动驾驶

详细参数与课程说明见 [SPIRENET_COOP.md](./SPIRENET_COOP.md)：

```powershell
$env:PYTHONUTF8 = '1'; $env:PYTHONIOENCODING = 'utf-8'
$env:PYTHONPATH = 'D:\ss_ai\python'

# 混合 2P / 3P / 4P A10 无人值守自动驾驶（达标后自动导出 COOP.snm）
& 'D:\ss_ai\.venv\Scripts\python.exe' -m sts2_rl.spirenet_coop_autopilot --run-name spirenet_coop_a10_all6 --profile full

# 纯 2P A10 专用自动驾驶（达标后自动导出 COOP_2P.snm）
& 'D:\ss_ai\.venv\Scripts\python.exe' -m sts2_rl.spirenet_coop_autopilot --run-name spirenet_coop_2p_a10_all6 --profile full_2p --party-mode 2p
```

WSL2 RTX 5070 2P 高吞吐档位（64 环境；需先将 `.wslconfig` memory 设为 28GB，并在计划重启 WSL 后恢复训练），在 WSL 的 bash 中于仓库根目录执行：

```bash
PYTHONPATH=python .venv/bin/python -m sts2_rl.spirenet_coop_autopilot --run-name spirenet_coop_2p_v22_a10_all6 --profile full_2p_wsl --party-mode 2p --eval-device cuda --eval-workers 8 --eval-pause-trainer
```

```powershell
$env:PYTHONPATH = 'D:\ss_ai\python'
# 6 专精 4P A10 随机阵容配对盲测基线
& 'D:\ss_ai\.venv\Scripts\python.exe' -m sts2_rl.eval_coop_vs_specialists --games 12 --workers 4
```

#### 第 4 步：打包发布与上游模型检查

完整的打包与发布命令（**只本地打包** / **只上传 GitHub** / **只上传创意工坊** / **一键全量发布**）见独立文档 [RELEASE.md](./RELEASE.md)。常用速览：

```powershell
# 一键重新打包玩家端 Mod 与 Workshop 工作区
.\scripts\package_player_mod.ps1 -Dtype fp16

# 检查上游 YuuLuo/spirenet 新模型与本地达标多人模型（支持 -DryRun 与 -RegisterWeeklyTask）
.\scripts\check_spirenet_and_release.ps1 -DryRun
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

- 项目总览与命令速查：[README.md](../README.md)
- 打包与发布指南（本地打包 / GitHub Release / 创意工坊）：[RELEASE.md](./RELEASE.md)
- SpireNet 19M 多人合作微调、自动驾驶与基准评估：[SPIRENET_COOP.md](./SPIRENET_COOP.md)
- AI 编程代理开发指引：[AGENTS.md](../AGENTS.md)
