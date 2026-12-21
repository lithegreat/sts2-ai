# 《杀戮尖塔 2》深度强化学习项目介绍与上手教学

这份文档面向**人类读者**（无论你是想在游戏里直接体验 AI 助手的玩家，还是想了解强化学习架构、自己动手训练模型的开发者），用尽量通俗的方式讲清楚这个项目是什么、为什么这样设计，以及如何一步步跑起来。

---

## 一、这个项目是什么？

简单来说，`sts2-rl` 做了两件事：

1. **训练一个“不作弊”的 AI 玩家**：通过启动多个无头（无界面）的《杀戮尖塔 2》游戏进程，让神经网络在大量对局中通过强化学习（PPO）自己学会打牌、选路线、买东西、喝药水。
2. **把它变成一个开箱即用的游戏 Mod（`Sts2AiAutoPlay`）**：把训练好的模型压缩成一个约 10 MB 的 `.s2m` 文件，放进纯 .NET 9 编写的推理引擎里。普通玩家装上 Mod 就能用，**不需要安装 Python、PyTorch 或显卡驱动**，支持单人也支持多人联机。

---

## 二、整体工作原理（从训练到进游戏）

整个系统分为**训练阶段**和**游玩阶段**：

```text
【训练阶段（Python + .NET 9 无头游戏）】
  多个无头游戏 Worker (SlayTheSpire2.exe --headless + Sts2Rl.Bridge)
        │  ① 只提取玩家肉眼可见的牌面/血量/意图/地图（严格公平）
        │  ② 打包成紧凑二进制帧，通过本地 TCP 发送
        ▼
  Python 训练主进程 (Entity-Token Transformer + PPO + CUDA bf16)
        │  ③ 输出合法动作概率，把动作 ID 发回游戏执行
        │  ④ 收集对局经验，更新神经网络权重，保存 checkpoint.pt
        ▼
  导出模型 (export_model.py) ──► model.s2m (FP16 权重)

【游玩阶段（纯 .NET 9 游戏内 Mod）】
  Sts2AiAutoPlay.dll + Sts2Rl.Inference.dll + model.s2m
        └──► 在游戏进程内直接用 CPU SIMD 推理（约十几毫秒一步）
             提供悬浮概率提示（Advisor）或全自动游玩（AutoPlay）
```

---

## 三、三个核心设计理念（为什么这么做？）

### 1. 严格 POMDP（绝不作弊的公平 AI）
很多游戏 AI 会直接读内存里的随机数种子或抽牌堆顺序，这相当于“开透视”。本项目从协议层就做了物理隔离：
- **抽牌堆只看“有哪些牌、各几张”**，顺序会被彻底打平排序，AI 永远不知道下一张抽什么。
- **不读取 RNG 状态、未揭示事件、未来掉落、怪物内部状态机**，并且有自动化测试（Hidden-State Invariance、Canary 审计）持续把关。
- **Actor 和 Critic 看到完全一样的信息**，保证 AI 学到的是人类也能理解的真实策略。

### 2. Entity-Token Transformer（把游戏元素当成“词元”）
《杀戮尖塔》里手牌数量、敌人数量、遗物数量每回合都在变化。因此模型没有用固定长度的扁平向量，而是把**玩家、每张手牌、抽牌堆条目、每个敌人、能力、遗物、药水、选项、地图节点**各自编码成一个 Token，交给 Transformer 去做自注意力交互——就像大语言模型理解句子一样理解当前战局。

### 3. 纯 .NET 9 SIMD 推理（零依赖分发）
训练需要 Python 和 NVIDIA GPU，但推理不需要。项目用 C# 重新实现了一套与 PyTorch 数值对齐的推理引擎（`Sts2Rl.Inference`），因此打包出来的玩家 Mod 只有几个 DLL 和一个 `model.s2m`，双击脚本就能装进游戏。

---

## 四、保姆级上手教程

### 场景 A：我想在游戏里直接体验 AI 助手 / 自动游玩

#### 第 1 步：打包 Mod
在项目根目录 `D:\ss_ai` 打开 PowerShell 7，运行：

```powershell
# 使用默认初始化权重测试打包（或通过 -CheckpointPath 指定你训练好的 .pt 模型）
.\scripts\package_player_mod.ps1 -Dtype fp16
```

脚本会自动完成：编译 `Sts2AiAutoPlay`、导出 `model.s2m`、在 `dist\Sts2AiAutoPlay\` 生成一键安装脚本，并同步在 `dist\Sts2AiAutoPlay_Workshop\` 构建通过官方规则自检的 Steam Workshop 上传工作区（可直接配合 `megacrit/sts2-mod-uploader` 的 `ModUploader.exe upload -w dist\Sts2AiAutoPlay_Workshop` 上传）。

#### 第 2 步：安装到游戏
进入 `dist\Sts2AiAutoPlay\`，双击运行 `Install_Sts2AiAutoPlay.bat`。它会自动查找 Steam 下的《杀戮尖塔 2》目录并将 Mod 复制到 `mods\Sts2AiAutoPlay\`。

#### 第 3 步：进游戏体验
启动游戏，在设置中启用 Mod。对局中可使用以下热键：

| 热键 | 功能 | 说明 |
|---|---|---|
| `F7` | 单步执行 | 立即让 AI 执行当前最优的 1 步（在 `ADVISOR` 或 `AUTO COMBAT` 局外界面也可用，HUD 中也提供 `Step [F7]` 按钮） |
| `F8` | 切换模式 | 在 **OFF（暂停）** / **ADVISOR（军师提示）** / **AUTO COMBAT（自动战斗）** / **AUTO FULL RUN（全程托管）** 之间循环 |
| `F9` | 切换速度 | 调整自动出牌间隔（`0.10s` / `0.25s` / `0.45s` / `0.80s` / `1.50s` / `2.50s`，HUD 按钮支持左/右键切换并自动保存） |
| `F10` | 折叠面板 | 展开或收起屏幕上的 AI HUD 面板 |

> 小贴士：
> - **可拖动现代化 HUD**：按住面板顶部标题栏可自由拖动到屏幕任意位置（自动钳制在窗口内并通过游戏官方 `ModStorage` API 持久化保存位置、折叠态、透明度与悬浮角标偏好，零全局文件系统访问），双击标题栏可一键复位回右上角；悬停在半透明面板上时会自动恢复清晰显示。
> - 新手推荐先用 **ADVISOR** 模式配合 `F7` 单步执行，或直接点击 HUD 推荐列表中的任意一条建议（带概率进度条）立即执行对应操作；同时支持通过顶部 `OFF / ADV / CMBT / FULL` 分段按钮一键直达任意模式，并用 `Tags` 按钮按需显隐卡牌与地图节点上的悬浮角标。
> - 玩家端默认启用可开关的轻量 **UXGuard** 护栏（防止无收益丢弃药水、优先领取免费金币/遗物、屏蔽非战斗死循环），内置动作防连点去重、连续 5 次执行失败自动切回 `ADVISOR` 暂停保护、**Save & Load（SL）重载韧性护栏**（`SaveLoadGuard`，兼容单人及联机队友重载并提供宽限期）、**联机协同让先**（`CoopYieldGuard`，当队友有高优先增益/减益/支援牌待打时短暂等待，含超时防死锁），以及 `AUTO COMBAT` 下战斗内 `CardSelect` 自动出牌与 `CardSelect`/`Treasure`/`Bundle`/`Skip`/`EndTurn` 悬浮概率角标。
> - 如需按角色使用不同专精权重，支持在 Mod 目录或官方 `ModStorage` 数据目录放入 `models\<CHARACTER>.snm`（由 `export_spirenet.py` 导出的 MIT SpireNet `v2.1` 全 6 角色纯 .NET 权重，单人按角色自动切换；联机优先按人数路由 `models\COOP_2P.snm` → 通用 `models\COOP.snm` → 单人专精模型，且仅控制本地席位并过滤本地悬浮角标，合作权重仅在盲测胜率达到门控阈值后自动部署）或 `models\<CHARACTER>.s2m`，未命中时自动回退至默认 `model.s2m`。

---

### 场景 B：我想自己跑测试、训练和评估 AI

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
# 1. 运行 Python 单元测试（含防泄漏、模型、推理对齐测试）
$env:PYTHONUTF8 = '1'; $env:PYTHONIOENCODING = 'utf-8'
Push-Location python
& 'D:\ss_ai\.venv\Scripts\python.exe' -m pytest -q
Pop-Location

# 2. 运行 C# 契约测试
$env:DOTNET_NOLOGO = '1'; $env:DOTNET_CLI_TELEMETRY_OPTOUT = '1'
dotnet run --project 'tests\Sts2Rl.Tests\Sts2Rl.Tests.csproj' --configuration Release
```

两套测试全部通过后，说明协议、模型和本地工具链已经就绪。

#### 第 3 步：启动 PPO 训练
在 `D:\ss_ai\python` 目录下运行（以铁甲战士、进阶 10、6 个并行无头 Worker 为例）：

```powershell
$env:PYTHONUTF8 = '1'; $env:PYTHONIOENCODING = 'utf-8'
$env:PYTHONPATH = 'D:\ss_ai\python'
& 'D:\ss_ai\.venv\Scripts\python.exe' -m sts2_rl.train `
    --characters IRONCLAD `
    --ascension 10 `
    --num-workers 6 `
    --total-updates 1000 `
    --save-every 20 `
    --eval-every 50
```

常用参数说明：
- `--recipe spirenet`：推荐的 SpireNet 对齐高吞吐训练配方（一键开启 `--reward-preset unbiased` 势能无偏奖励与线性 `[-0.5, 2.5]` HL-Gauss、`--gamma 0.9998 --gae-gamma 1.0 --gae-lambda 0.99 --macro-gae-lambda 0.99`、`--ppo-epochs 1 --ppg-every 0 --dropout 0.0`、`--minibatch-size 4096 --micro-batch-size 512` 梯度累积、`--lr 9e-5 --lr-schedule constant --kl-lr-target 0.01 --target-kl 0.03`、`--acting-weights ema`、`--shaping-min-scale 1.0 --hard-seed-prob 0.0`、`--uniform-kl-by-screen` 含 `CARD_SELECT=0.0005` 防坍塌势垒及 `--episode-gated-rollout` 整局门控跨段 GAE；仍可用任意显式 CLI 参数逐项覆盖）。
- `--actor-procs <K>`：启用 `K` 个独立多进程异步 Actor（`actor_pool.py`，突破单进程 Python GIL，单卡 Windows WDDM 推荐 `--actor-procs 2 --num-workers 80` 配合 `--headless-stdio --cuda-graphs`，支持 `--resume` 无缝续训与零拷贝 `GpuSampleBlock` 直传）。
- `--acting-weights ema|online`：指定采样行为策略使用 EMA 影子权重（SpireNet 推荐）还是在线权重；`--learner-cuda-graphs` 可选启用训练期分桶静态 CUDA Graph 加速（`BucketedTrainStepGraph`）。
- `--resume <checkpoint.pt>`：从上次中断的检查点恢复训练（保留优化器状态与步数）；搭配 `--migrate-hlgauss` 可将已训练的标量 Critic（`--value-bins 1`）按指数族高斯投影无损迁移为 51-bin HL-Gauss Critic。
- `--init-weights <checkpoint.pt>`：仅加载模型权重进行热启动（重置优化器与计数器；自动兼容特征维数零扩展与标量→HL-Gauss 价值头投影），适用于课程学习阶段切换（例如从 A0 迁移到 A10）。
- `--model-preset 4m|5m|12m|19m`：选择 SpireNet 风格 v3 模型容量规格（`4m` 对应 `d=224, ffn=1024, 4L` ~4.1M 高吞吐起点；默认搭配 100 维公平 CALC/DAG/FORECAST 特征与 `--value-bins 51` HL-Gauss 分布式 Critic）。
- `--backend headless-host`（默认 `godot`，可选 `--headless-stdio` 与 `--auto-workers`）：切换到基于 `SpireHost.Core` + `SpireHost.Driver.*` 的纯 .NET 9 无 Godot 高速无头后端（单 Worker 仅 ~145 MiB 内存，支持零 TCP 二进制管道与 200-Worker 动态内存预算）。
- `--auto-curriculum` / `--kickstart-teacher <ckpt.pt>` / `--spirenet-teacher <ckpt.pt|weights_dir>`：开启基于滚动胜率的 A0→A20 自动进阶课程（`curriculum.py`），使用自研小模型→大模型 Kickstart 蒸馏（`kickstart.py`），或直接加载单角色/全 6 角色 SpireNet v2.1 19M/4M EMA 权重进行跨架构在线双帧蒸馏（`spirenet_teacher.py`，需配合 `--backend headless-host`，按需同步输出 `SpireHost.Obs` 公开帧并 1:1 投影至 539 维动作空间；`--kickstart-phase 0` 老师带飞纯监督，`--kickstart-phase 1` 支持 `--double-buffer` 重叠学生 CUDA Graph 采样与长度分桶 `batch=256` 批量标注，并支持 `--spirenet-strategic-smooth` 与 `--kickstart-v-coef 0.0` 去价值头冲突）。
- `--no-watchdog`：关闭内置的防局部最优持续监控与自动纠偏看门狗（`watchdog.py`）。
- `--num-workers`：并行无头游戏数量（支持正整数或 `auto`；设为 `auto` 时自动开启无硬上限动态扩缩容，仅按物理内存预算 `--min-free-ram-gb` / `--max-training-ram-gb` 自动增减 Worker，不再受固定上限截断）。
- `--hard-seed-prob 0.25` / `--hard-floor-threshold 24`：按概率回放高楼层惜败的**训练种子**（不影响评估种子隔离），加速攻克难点。
- `--card-ban-episode-prob 0.20 --card-ban-frac 0.30`（或 `--card-ban-prob`）：SpireNet 风格双参数随机禁牌，在 20% 的训练局中从当前角色的非基础可抓卡池（~85 张）均匀禁掉 30%（~25 张，完整送入 48 槽 `ban_proj` 不截断），防止策略陷入固定卡组局部最优。
- `--no-popart` / `--no-entity-priors` / `--prior-blend`：控制 PopArt 自适应价值归一化与结构化实体先验初始化（`schemas/entity_priors_v1.json`）。
- `--max-vram-fraction 0.75`：强制限制 PyTorch 显存预算比例，超出前自动保护。
- `--steam-presence`：可选开启在 Steam 好友列表中实时展示当前 AI 训练进度（AppID 2868840，**默认关闭**）。
- `--no-bf16`：如果显卡不支持 `bfloat16`，可加此参数关闭。

#### 第 4 步：离线评估与配对对比（含分遭遇战损归因与自动进阶爬梯）
训练完成后，可用独立评估种子集（支持 `--panel dev|blind` 互斥面板、`--games-jsonl` 导出逐局记录与 `--compare` 配对种子对比）测试胜率、分遭遇掉血/致死率归因（Top-10 难点怪物）以及 `A0→A20` 自动进阶爬梯（默认使用贪心策略 `--temperature 0.0` 和 EMA 权重）：

```powershell
$env:PYTHONPATH = 'D:\ss_ai\python'
# 单进阶评估（自动输出分遭遇战损 Top-10 与 JSON / games.jsonl 报告）
& 'D:\ss_ai\.venv\Scripts\python.exe' -m sts2_rl.eval `
    --checkpoint <path\to\checkpoint.pt> `
    --backend headless-host `
    --panel dev `
    --character IRONCLAD `
    --ascension 10 `
    --num-episodes 16 `
    --num-workers 4 `
    --output eval_a10.json `
    --games-jsonl eval_a10_games.jsonl

# 配对种子对比两个模型的评估结果：
& 'D:\ss_ai\.venv\Scripts\python.exe' -m sts2_rl.eval --compare eval_a_games.jsonl eval_b_games.jsonl

# 自动进阶爬梯评估（从 A0 爬到 A20，胜率达 --ladder-threshold 即晋级）
& 'D:\ss_ai\.venv\Scripts\python.exe' -m sts2_rl.eval `
    --checkpoint <path\to\checkpoint.pt> `
    --character IRONCLAD `
    --ascension-ladder `
    --ascension-start 0 `
    --ascension-max 20 `
    --ladder-threshold 0.5 `
    --num-episodes 16 `
    --output eval_ladder.json
```

#### 第 5 步：将训练好的模型导出给玩家 Mod
```powershell
.\scripts\package_player_mod.ps1 -CheckpointPath <path\to\checkpoint.pt> -Dtype fp16
```

然后重新运行 `dist\Sts2AiAutoPlay\Install_Sts2AiAutoPlay.bat` 即可把新大脑装进游戏。

#### 第 6 步（可选）：SpireNet 19M 多人合作微调与基准评估
如需基于 MIT SpireNet `v2.1` 权重进行 2P/3P/4P 全 6 角色 A10 合作微调、启动无人值守自动驾驶（含混合 2P/3P/4P 动态课程、子进程隔离盲测与 `COOP.snm` / `COOP_2P.snm` 门控部署）或跑 6 专精配对盲测基线，请参阅独立专题文档 [SPIRENET_COOP.md](./SPIRENET_COOP.md)：

```powershell
$env:PYTHONPATH = 'D:\ss_ai-spirenet\python'
# 启动独占全速档微调（自动联动 spirenet_tb_bridge）
python -m sts2_rl.spirenet_coop_finetune --profile full --run-name spirenet_coop_a10_all6
# 启动混合 2P/3P/4P 无人值守自动驾驶监督器
python -m sts2_rl.spirenet_coop_autopilot --run-name spirenet_coop_a10_all6 --profile full
# 启动纯 2P A10 专用自动驾驶监督器（导出 COOP_2P.snm）
python -m sts2_rl.spirenet_coop_autopilot --run-name spirenet_coop_2p_a10_all6 --profile full_2p --party-mode 2p
# 6 专精 4P A10 随机阵容配对盲测基线
python -m sts2_rl.eval_coop_vs_specialists --games 12 --workers 4
```

---

## 五、常见问题（FAQ）

**Q1：训练会弄乱我的 Steam 个人存档吗？**  
不会。无头 Worker 运行在隔离的 `runtime/` 工作目录中，不会向游戏原始安装目录或个人 Steam 存档写入任何内容。

**Q2：多人联机时开 Mod 会出问题吗？**  
`Sts2AiAutoPlay` 使用官方联机同步接口（`ActionQueueSynchronizer`、`VoteForMapCoordAction`、`MerchantSynchronizer`），且只控制本地玩家自己的操作。

**Q3：为什么评估种子和训练种子要分开？**  
如果 AI 在训练时背熟了某些固定种子，评估分数就会虚高。项目在底层把种子空间按最高位一分为二（训练 `[0, 0x7FFFFFFF]`，评估 `[0x80000000, 0xFFFFFFFF]`），确保评估结果真实反映泛化能力。

**Q4：无头训练时为什么比正常玩游戏快很多？会不会改动游戏规则或影响玩家 Mod？**  
不会改动任何游戏规则，也不会影响玩家端 Mod。无头桥接层 `Sts2Rl.Bridge` 一方面通过原生 C# 零拷贝特征流减少 Python 侧解码开销，另一方面内置了训练专用的视觉延迟补丁（`TrainingSpeedPatches.cs`）与两段式动态空闲帧率节流（`BridgeMod.cs`），仅在无头训练时跳过打击顿帧（`NHitStop.DoHitStop`）、特效（VFX）及选牌/宝箱防误触冷却（`_openedTicks`），并自动领取金币奖励与防止 `REWARD/EVENT` 卡死。这些补丁永远不会被 `Sts2AiAutoPlay` 加载。

---

## 六、延伸阅读

- 项目总览与命令速查：[README.md](../README.md)
- SpireNet 19M 多人合作微调、自动驾驶与基准评估：[SPIRENET_COOP.md](./SPIRENET_COOP.md)
- AI 编程代理开发指引：[AGENTS.md](../AGENTS.md)
