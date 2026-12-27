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

#### 第 1 步：打包或获取 Mod
如果你从源码打包，在项目根目录运行（Windows 与 WSL2 相同）：

```bash
python scripts/package_player_mod.py
```

脚本会自动完成：编译 `Sts2AiAutoPlay`、导出 6 个单人专精 `.snm` 与多人 `COOP.snm`（固定的通用合作权重来自子模块，需先执行 `git submodule update --init third_party/spirenet-universal`）、在 `dist\Sts2AiAutoPlay\` 生成一键安装脚本，并同步在 `dist\Sts2AiAutoPlay_Workshop\` 构建通过规则 1–5 PE 自检的 Steam Workshop 上传工作区。

#### 第 2 步：安装到游戏
> 要求游戏使用 `public-beta` 分支（`v0.115.0` 及以上），不支持正式版。Mod 依赖该版本新增的 `extra_dlls` 与 `ModStorage`，旧版游戏加载时会报 `System.Reflection.ReflectionTypeLoadException`；清单中的 `min_game_version` 让旧版游戏改为提示版本不支持。

进入 `dist\Sts2AiAutoPlay\`，双击运行 `Install_Sts2AiAutoPlay.bat`。它会自动查找 Steam 下的《杀戮尖塔 2》目录并将 Mod 复制到 `mods\Sts2AiAutoPlay\`（Steam 玩家也可以直接从创意工坊订阅）。

#### 第 3 步：进游戏体验
启动游戏，在设置中启用 Mod。对局中可使用以下热键：

| 热键 | 功能 | 说明 |
|---|---|---|
| `F7` | 单步执行 | 立即让 AI 执行当前最优的 1 步操作（HUD 中也提供 `Step [F7]` 按钮，也可直接点击 Top-5 列表中的任意推荐动作） |
| `F8` | 切换模式 | 在 **OFF（暂停）** / **ADVISOR（军师提示）** / **AUTO COMBAT（自动战斗）** / **AUTO FULL RUN（全程托管）** 之间循环（也可点击 HUD 标题栏的模式标签切换，右键反向） |
| `F9` | 切换速度 | 调整自动出牌间隔（`0.10s` / `0.25s` / `0.45s` / `0.80s` / `1.50s` / `2.50s`，HUD 按钮支持左/右键切换并自动记忆） |
| `F10` | 折叠面板 | 展开或收起屏幕上的 AI HUD 面板 |

> 小贴士：
> - **双风格 HUD 切换**：新用户默认启用贴合《杀戮尖塔 2》原版卡牌奖励/战利品界面画风的**尖塔风格**（复用游戏内建 `reward_banner.png` 羊皮卷丝带标题栏与右耳折叠扣、`reward_panel.png` 双层破边外框与深色内底、`reward_item_button.png` 碧青/鎏金奖励条、`reward_skip_button.png` 尖头六边形按钮与分语言原版字体），已有旧版设置的用户更新后自动保持原有的暗色毛玻璃**经典风格**；点击展开面板标题栏的 `尖塔` / `经典` 按钮即可实时切换，选择自动持久化保存。
> - **可拖动 HUD**：按住面板顶部标题栏可自由拖动到屏幕任意位置（经由官方 `ModStorage` 持久化保存，双击标题栏复位至右上角）；支持透明度调节；`胜率`、`概率` 两个按钮分别开关选项上的胜率变化角标和推荐概率角标（工具栏依次为 走一步、速度、`Δ` 阈值、胜率、概率）。可点击控件带有亮色边框（尖塔风格为原版奖励条/尖头六边形按钮，经典风格为蓝底亮边），只读信息为内凹暗底，纯灰按钮暂时不可用。角标跟随卡牌移动，相同的牌每张都标，滚出列表或屏幕后隐藏。药水弹窗里，饮用/投掷和丢弃按钮的角标都在各自按钮左侧；饮用/投掷显示推荐使用它的概率（多个目标时相加）。不开弹窗时，顶栏药水图标下方显示使用概率（丢弃的胜率变化仅在弹窗里）；最推荐的动作是丢弃这瓶药水时，改为红框框住图标并标注 `★ 丢弃 X%`。鼠标移到药水栏上或弹窗打开时，图标角标隐藏。
> - **最优动作高亮**：AI 最推荐的动作对应的卡牌、按钮、地图节点、商品或药水外面套一个手绘墨线风格的闪烁金圈（丢弃药水为红色）；药水弹窗打开后框在“饮用/投掷”或“丢弃”按钮上。手牌的框跟着那张牌，被上面的牌挡住的部分同样不显示。跟随 `概率` 按钮开关。
> - **目标标记**：拿起指向性的牌，或使用药水进入选目标状态时，每个可选目标（敌人或联机队友）身上显示 AI 对“打向它”的推荐概率，其中最高的一个标 `★` 并套金色闪烁框；放下或打出后消失。联机营火的愈合概率平时显示在“愈合”按钮上，点击后进入选目标时改为显示在各个队友身上。跟随 `概率` 按钮开关。
> - **精简模式**：点击标题栏的 `精简` 按钮后，面板只显示排名第一的一行推荐操作，标题栏保留胜率和透明度按钮（等待状态与告警/让先提示仍会出现），点 `完整` 切回；选择自动记忆。告警和队友提示显示在推荐行下方，提示出现或消失时推荐行位置不变，可以停住鼠标连续点击。
> - **胜率变化**：`胜率` 标题旁显示最近一步带来的变化量（百分点；颜色按界面语言的股市习惯：`zhs` / `zht` / `jpn` 红涨绿跌，`kor` 红涨蓝跌，其他语言绿涨红跌）；胜率数值、局势分和预计血量同样配色（好用上涨色、差用下跌色）；精简或折叠时跟在标题栏胜率后面。这一步没有改变胜率或变化小于阈值时不显示；阈值用工具栏的 `Δ` 按钮切换（0.1 / 0.3 / 0.5 / 1 / 2 / 5 个百分点，默认 0.3，左键下一档、右键上一档，自动记忆）。它是前后两次评估之差，联机时包含队友的操作，切换界面也可能引起变化；读档、离开本局或暂停 AI 后清零。
> - **界面语言**：HUD 面板与推荐动作名称跟随游戏语言，支持 `eng` / `zhs` / `zht` / `deu` / `fra` / `jpn` / `kor` / `ptb` / `rus` / `esp`（`spa` 共用 `esp`），其他语言和缺失项回退英文。文案在 `data/i18n/<语言代码>.json`（源文件 `src/Sts2Rl.PlayerMod/i18n/`）；新增语言只需复制 `eng.json` 并按游戏语言代码命名，无需改代码。
> - **等待状态**：敌方回合、动画或打开其他界面时，面板保留上一次的胜率等信息，推荐行变灰；调试构建在等待超过 2 秒时把原因记入 `godot.log`（`Waiting for a decision: …`）。
> - **联机队友操作中 / 烧脑中**：队友正在实际结算动作（出牌/用药动画）时，面板、角标和高亮框以灰色预览显示并提示“队友操作中，别急”，等结算完再出手；队友在战斗中停在选牌界面思考（不论由卡牌、药水还是遗物/能力触发）时，同样以灰色预览显示并提示“队友烧脑中，别急”，默认等待 10 秒后自动继续，也可按 `F7` 或直接点击推荐行立即跳过；战斗外队友独立敲牌或结算各自事件选项时不阻塞本地行动。
> - **非战斗胜率与选项预估**：非战斗界面的胜率、局势分和预计剩余层数都在“地图局面”（与地图界面相同、没有待做选择的决策）上评估，因此不计入尚未做出的选择（章节首领战后地图上没有可走节点，这时以首领节点构造）；推荐比例和自动操作仍按当前界面。角标和推荐列表的 `+1.2%` 是“假设选了它”的胜率减去当前胜率，所以**当前胜率加上它通常就是选完后显示的胜率**；同时发生其他变化（遗物被动效果、其他奖励）时会不同。覆盖的选项：
>   - 选牌奖励、商店买牌/遗物/药水（扣金币）、特殊卡牌奖励、卡组包、宝箱和奖励里的遗物/药水、古神事件的遗物、营地回复（只计回血量）、删牌、升级与附魔选择。
>   - **营地选项**：锻炼、添火、回复（伍比）、克隆、孵化、进化按实际结果计算；烹饪按最好的一对牌计算（标“最高”，含 5 点最大生命），牌组大时要等几秒；挖掘给随机遗物，不显示。
>   - **取最合适的一张**（标“最高”）：商店删牌服务（扣费）、删牌/升级奖励、营地锻造按牌组里数值最高的那张算，只有选中那张才与新胜率相等。
>   - **重掷**（标“期望”，选完新牌后的胜率通常与它不同）：从公开卡池按基础稀有度概率（不含隐藏的保底偏移）计算“新一批里挑最好的（可跳过时不低于 0）”的期望值，忽略随机升级；卡池有几十张牌，数值晚一两秒出现。
>   - **变化**（标“期望”）：“删掉这张牌的变化”加上“从变化卡池随机得到一张牌的平均变化”。逐对精确计算需要上千次评估，两者在模拟器里平均相差约 0.3 个百分点（最大约 1）。结果固定的变化（如利爪遗物变出的撕咬）按实际结果计算。数值几秒后出现。
>   - **丢弃药水**：打开药水弹窗时显示在“丢弃”按钮下方（写作“丢弃 -0.8%”，不是饮用的效果），战斗中也有（以当前战斗局面为基准，弹窗打开时才计算）。防呆规则在多数场合不推荐丢药水，因此通常不出现在推荐列表里。
>   - **跳过 / 离开**：卡牌奖励跳过、宝箱跳过、商店离开、奖励界面继续等不改变局面，固定显示“基准”（其他数值就是相对它的变化），仅在同屏有其他数值时显示。
>   - **不预估**：战斗中（丢弃药水除外）、其他事件选项，以及拾取时有效果的遗物（加牌/升级牌/加最大生命/金币等，`AfterObtained`，约四分之一的遗物和多数涅奥遗物），因为假设帧无法还原这些效果。
>
>   估算值不受 `Δ` 阈值影响。无界面模拟（单人 A10，30 局，约 800 个选择点）中预测与实际相差不超过 0.1 个百分点的比例为选牌 92%、升级 99%、删牌 100%；回复、遗物、药水在另外几局抽查中多数逐字节一致。数值大小是否准确未单独验证。
> - **联机胜率**：联机时显示胜率和预计剩余层数（模拟器里 AI 打下去的估计，4 人几乎总是很高）。选项胜率变化只标你自己座位的选项，数值是全队胜率的变化；胜率很高时（3、4 人常见）多数显示 0.0。升级的方向和 2 人局选牌排序不如单人稳定（数据见 [SPIRENET_COOP](SPIRENET_COOP.md) 第七节）。
> - **未知牌警告**：当前决策中出现模型词表以外的牌（游戏更新新增或其他 Mod 添加）时，HUD 显示黄色横幅并列出牌名。只做提示，不会暂停自动操作。
> - **调试日志**：默认不输出诊断日志。用 `python scripts/package_player_mod.py --debug` 打包（发布时 `release.py --debug`）后，`godot.log` 每分钟输出一行 `Main-thread tick cost`（扫描界面 / 编码 / HUD 刷新的平均与最大毫秒数，用于排查掉帧），并记录等待原因。
> - **不支持的角色**：使用其他 Mod 的自定义角色时（单人或联机）没有对应模型，HUD 显示“不支持当前角色”，不做推荐和操作。
> - **防呆与联机护栏**：始终开启，防止无收益丢弃药水、优先领取免费金币/遗物、拦截非战斗死循环（`SpireNetCycleGuard`）、连续 5 次执行失败自动切回 `ADVISOR` 暂停、支持单人/多人 Save & Load 重载宽限期（`SaveLoadGuard`），以及联机队友先手让先与选牌等待（`CoopYieldGuard`，超时 10 秒自动接管或按 `F7` 直接跳过）。
> - **自动模型切换**：单人自动加载 `models\<CHARACTER>.snm`；联机按人数自动优先路由 `models\COOP_2P.snm` → `models\COOP.snm` → 角色专精 `.snm`，且始终只控制本地席位并仅在本地卡牌/按钮上显示悬浮角标。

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
