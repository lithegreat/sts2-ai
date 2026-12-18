# Phase 0 侦察与架构规划（STS2 / 铁甲战士 / A10）

- 日期：2026-12-18
- 状态：**环境门禁已通过**（原阻塞项已修复；Phase 1 观测协议与防泄漏单测已完成，见 `docs/PHASE1_CONTRACT.md`）
- 约束：Windows 11 原生、无 WSL2；严格 POMDP 公平观测；Actor/Critic 共享同一份可见观测。

## 1. 实测环境

| 项目 | 实测结果 |
|---|---|
| Shell | PowerShell 7.7.1 Core（Win32NT，OS 10.0.26340） |
| 工作区 | `D:\ss_ai`，初始为空目录（现仅新增本文件），路径长度 8，无空格/非 ASCII，未初始化 Git |
| CPU | Intel Core i5-14600KF，14 核 / 20 逻辑线程 |
| 内存 | 31.83 GB 可见，18.28 GB 空闲（查询时） |
| GPU / 驱动 | NVIDIA GeForce RTX 5070，compute capability **12.0**，驱动 621.47，显存 12227 MiB（空闲 8755 MiB、已用 3190 MiB，查询时） |
| `nvidia-smi` | 正常返回；CUDA UMD 13.5 |
| `py` / `python` | Python launcher 3.14；`py --list` **仅有 3.14**；`py -3.12` 返回 `No suitable Python runtime found` |
| 全局 Python | 3.14.3，`torch` 未安装、`pytest` 未安装 |
| `.venv` | `D:\ss_ai\.venv\Scripts\python.exe` 不存在 |
| `dotnet` | `10.0.100-rc.1.25451.107`（仅此一个 SDK；无 `C:\Program Files\dotnet\packs`） |
| .NET 运行时 | 6.0.36、8.0.24、10.0.7；**系统级无 9.x** |
| MSVC `cl.exe` | 未找到；VS 2022 Community/BuildTools 常见路径均不存在（可选原生扩展不阻断，回退纯 Python/NumPy） |
| 包管理器 | `winget 1.30.320`、`uv 0.9.13`、choco 可用 |
| 残留进程 | 查询时无 `SlayTheSpire2` / `dotnet` 进程 |

## 2. 游戏与程序集事实（只读核实）

- 安装目录：`D:\SteamLibrary\steamapps\common\Slay the Spire 2`（存在，路径含空格，已全程加引号）。
- Steam：appid `2868840`，buildid `27301894`，大小约 3.17 GB。
- `release_info.json`：`version=v0.115.0`，`commit=5b7e59a8`，`date=2026-12-10T22:46:58+00:00`，`main_assembly_hash=241414375`。
- 目标程序集：`data_sts2_windows_x86_64\sts2.dll`
  - 大小 10,914,816 字节；文件版本 `0.1.0.0`；产品版本 `0.1.0+5b7e59a80e72ecce9b65546a7fcf7bd1baa35a07`。
  - SHA-256：`395DC11003EA6ABED934D9CE13CEC62C151715B30399A0D7805978A4E3BDBBF0`。
  - `sts2.xml` 文档 SHA-256：`BF6C7683246960AEDD7C581F4ED045CEC64B571A3F062D38EDC877B474EEA1E6`（22,600 个 member）。
- 程序集元数据（`System.Reflection.Metadata` 只读读取）：`sts2, Version=0.1.0.0`，10,867 个 TypeDef、57,486 个 MethodDef；PE 为 `WindowsCui`、`ILOnly`，**托管入口点 token 为 0**。
- `sts2.runtimeconfig.json`：`tfm=net9.0`，`includedFrameworks=Microsoft.NETCore.App 9.0.7`；游戏目录自带 .NET 9.0.7 运行时文件。
- 程序集引用含 `GodotSharp 4.5.1.0`、`Sentry.Godot 1.0.0.0`、`Steamworks.NET 1.0.0.0`、`0Harmony 2.4.2.0` 等；`sts2.deps.json` 列出 `GodotSharp/4.5.1`、`sts2/0.1.0`。
- 结论：`sts2.dll` 是 **Godot 4.5.1 托管的 .NET 9 类库**（游戏插件），不是可直接由 `dotnet sts2.dll` 启动的独立主机；大量流程依赖 Godot 引擎/Node 生命周期。

### 2.1 已核实的 CLI / 启动线索

从 `sts2.dll` 用户字符串与元数据核实到：`--headless`、`--seed`、`--mode`、`--scenario`、`--mp-peer`、`--force-steam`、`--force-sentry`、`--no-pager`，以及 `autoslay.true`、`autoslay.mode.standard`、`autoslay.seed` 等片段。未执行游戏进程。

### 2.2 已核实的 `sts2.dll` API（仅列本设计会用到的名称）

通过元数据（字段/属性/方法名）与 `sts2.xml` 交叉核实；未列出的 API 不进入实现：

| 领域 | 已核实类型与成员 |
|---|---|
| 关卡运行态 | `MegaCrit.Sts2.Core.Runs.RunState`：`Players`、`Acts`、`CurrentActIndex`、`Act`、`Map`、`VisitedMapCoords`、`CurrentMapCoord`、`RunLocation`、`MapPointHistory`、`ActFloor`、`TotalFloor`、`IsGameOver`、`GameMode`、`AscensionLevel`、`Rng`；静态方法 `CreateForNewRun`、`CreateForTest`、`FromSerializable` |
| 战斗态 | `MegaCrit.Sts2.Core.Combat.CombatState`：`RunState`、`Allies`、`Enemies`、`Creatures`、`Players`、`RoundNumber`、`CurrentSide`、`Encounter`；`CombatManager` 类型存在 |
| 玩家 | `MegaCrit.Sts2.Core.Entities.Players.Player`：`Character`、`Creature`、`Relics`、`Potions`、`PotionSlots`、`Gold`、`Deck`、`PlayerCombatState`、`PlayerRng`、`Piles`；`PlayerCombatState`：`Hand`、`DrawPile`、`DiscardPile`、`ExhaustPile`、`PlayPile`、`Energy`、`MaxEnergy`、`Stars`、`TurnNumber`、`Phase` |
| 牌堆 | `MegaCrit.Sts2.Core.Entities.Cards.CardPile`：`Type`、`Cards`、`GetCards`、`ContentsChanged`、`AddInternal`、`RandomizeOrderInternal`（仅用于测试构造，不用于观测） |
| 卡牌 | `MegaCrit.Sts2.Core.Models.AbstractModel.Id`；`CardModel`：`Pile`、`Owner`、`EnergyCost`、`CanonicalEnergyCost`、`CurrentStarCost`、`TargetType`、`CurrentUpgradeLevel`、`IsUpgraded`、`IsPlayable`、`CanPlay`、`CanPlayTargeting(Creature)`、`CurrentTarget`、`HasBeenRemovedFromState` |
| 生物/怪物 | `MegaCrit.Sts2.Core.Entities.Creatures.Creature`：`CurrentHp`、`MaxHp`、`Block`、`Side`、`Powers`、`Monster`、`Player`、`CombatId`、`SlotName`、`IsAlive`；`MonsterModel`：`MoveStateMachine`、`NextMove`、`IntendsToAttack`、`Title`、`MinInitialHp`、`MaxInitialHp`、`Rng`、`RunRng` |
| 意图 | `MegaCrit.Sts2.Core.MonsterMoves.Intents.AbstractIntent`：`IntentType`；`IntentType` 字段含 `Attack`、`Buff`、`Debuff`、`Defend`、`Escape`、`Heal`、`Hidden`、`Summon`、`Sleep`、`Stun`、`StatusCard`、`CardDebuff`、`DeathBlow`、`Unknown`；具体意图类型含 `AttackIntent`、`MultiAttackIntent`、`SingleAttackIntent`、`DefendIntent` 等。**`NextMove`/`Rng` 绝不直接序列化**，意图必须按 UI 可见性投影。 |
| 模型计数/数值来源 | `PowerModel`：`Amount`、`AmountOnTurnStart`、`DisplayAmount`、`DisplayAmount`/`StackType`、`IsVisible`、`Id`（继承）；`RelicModel`：`StackCount`、`DisplayAmount`、`ShowCounter`、`IsUsedUp`、`Status`；`PotionModel`：`Usage`、`TargetType`；`Creature.Powers` |
| 动作 | `MegaCrit.Sts2.Core.GameActions.PlayCardAction`、`UsePotionAction`、`EndPlayerTurnAction`、`MoveToMapCoordAction`、`PickRelicAction`、`DiscardPotionGameAction` 等；基类 `GameAction`；`ActionQueueSet.EnqueueWithoutSynchronizing(GameAction)`；`ActionExecutor`；`ActionQueueSet` |
| 官方 Mod 入口 | `MegaCrit.Sts2.Core.Modding.ModManager`（`Initialize`、`AssociateAssemblyWithMod`、`LoadExtraDlls`、`CallMetricsHooks` 等）、`ModInitializerAttribute`、`ModManifest`（`extraDlls`、`extraPcks`） |

## 3. 当前阻塞（必须先处理）

1. **无 Python 3.12 与 `.venv`，无 `torch`**：无法运行 `torch.__version__`、`torch.version.cuda`、`torch.cuda.get_device_capability()`、`bf16` matmul+backward 或 `torch.cuda.mem_get_info()` 自检。GPU 驱动报告 `compute_cap=12.0` 只能说明硬件/驱动就绪，不能替代 PyTorch CUDA 验证。
2. **系统无 .NET 9 SDK/运行时**（仅 .NET 10 RC1 SDK 与 6/8/10 运行时）：无法按约束编译/运行 `net9.0` 宿主或 Mod；游戏目录虽自带 .NET 9.0.7 运行时，但缺少 SDK 也无 `packs`。
3. **宿主形态需确认（架构事实）**：`sts2.dll` 无托管入口且依赖 GodotSharp；纯 `dotnet` 控制台进程不能直接承载它。推荐使用游戏自带 .NET 9 运行时 + 官方 Mod 入口（`ModInitializerAttribute`/`ModManager`），由 `SlayTheSpire2.exe --headless` 启动无头对局，在进程内运行 C# 桥接与提取器；这需要把“dotnet Worker”解释为“游戏无头 Worker（内部为 .NET 9 托管）”，或在 Phase 2 先做独立宿主可行性 spike。
4. **MSVC `cl.exe` 缺失**：仅影响可选原生加速，不阻断；按要求回退纯 Python/NumPy。

### 3.1 修复命令（PowerShell 7；当前未执行）

```powershell
winget install --id Microsoft.DotNet.SDK.9 --exact --source winget --accept-package-agreements --accept-source-agreements
winget install --id Python.Python.3.12 --exact --source winget --accept-package-agreements --accept-source-agreements
# 重开终端后：
py -3.12 --version
dotnet --list-sdks
py -3.12 -m venv .venv
$env:PYTHONUTF8 = "1"
$env:PYTHONIOENCODING = "utf-8"
& .\.venv\Scripts\python.exe -m pip install --upgrade pip
& .\.venv\Scripts\python.exe -m pip install torch --index-url https://download.pytorch.org/whl/cu128
& .\.venv\Scripts\python.exe -m pip install numpy pytest tensorboard
```

说明：已只读确认 winget 源存在 `Microsoft.DotNet.SDK.9 9.0.321` 与 `Python.Python.3.12 3.12.10`；PyTorch `cu128` 索引返回 HTTP 200，并列出 `torch-2.9.1+cu128-cp312-cp312-win_amd64.whl`。依赖就绪后需重跑 Phase 0 CUDA/bf16/显存自检。

## 4. 推荐架构（进入编码前需确认宿主形态）

```text
Python 训练进程（唯一 CUDA 进程）
  ├─ 先拉起 N 个无头游戏 Worker（全部就绪后才初始化 CUDA）
  ├─ Loopback TCP 监听 127.0.0.1:0，每 Worker 一条长连接（TCP_NODELAY）
  │    Python→Worker: RESET / STEP(action_id)
  │    Worker→Python: HELLO / TRANSITION(二进制观测帧, 合法动作掩码, done)
  └─ Entity-Token Transformer（Actor+Critic 共享公平观测）→ PPO + EMA + Checkpoint

无头游戏 Worker（SlayTheSpire2.exe --headless + 官方 Mod 入口，游戏自带 .NET 9 运行时）
  ├─ FairPlayProjection：只从运行态提取白名单可见字段
  ├─ 规范化二进制编码器：局部索引重映射、Ordinal 排序、抽牌堆打平排序
  ├─ 动作适配器：把 action_id 映射到经核实的 GameAction
  └─ 防孤儿：stdin EOF 监视线程 + 父 PID 监视 + （Python 侧）Job Object kill-on-close
```

### 4.1 严格 POMDP 观测
- 单一 `PlayerVisibleSnapshot` 白名单 DTO；Actor 与 Critic 使用完全相同的张量，无非对称 Critic。
- 手牌保留 UI 顺序；弃牌/消耗堆按规范键排序；抽牌堆只保留数量与按 `(card_id, upgrade_level)` 排序的多重集；不读取或输出抽牌顺序。
- Buff/Debuff 仅输出 UI 可见类型、层数/显示值；意图仅输出 UI 展示的类型与数值；`HiddenIntent`/`Unknown` 或未揭示招式输出未知占位，不泄露 `NextMove`、AI 内部状态或随机骰点。
- 所有内部实体标识（如 `CombatId`、`NetId`、对象哈希）不进入线协议；实体按当前帧规范顺序重映射为局部索引。卡牌/遗物/怪物类型 ID 映射到版本化数值词表，词表按 `StringComparison.Ordinal` 排序。
- 禁止任何随机结果预演：提取器不调用 RNG、不调用打乱顺序方法、不做动作结果模拟；只输出确定性的当前面板数值（力量/易伤/虚弱等修正后的展示值）。
- 协议帧：固定二进制头（magic、协议版本、消息类型、序号、payload 长度、小端 payload）；热路径无 JSON。Python 为监听端（端口 0），Worker 反向连接，避免游戏进程监听端口。

### 4.2 测试契约（Phase 1 门禁）
- **Hidden-State Invariance**：同一可见状态的两组世界（不同 RNG/种子、打乱抽牌堆顺序、篡改未揭示事件与未来掉落）→ C# 导出帧、Python 解码特征、送入神经网络的 Tensor 三者逐位一致（`uint8` 视图比较）；另加可见字段变更的正向对照，防止“永远输出常量”的假通过。
- **Canonical Draw-Pile**：抽牌堆随机打乱 100 次，观测字节与特征向量零变化。
- **Canary Field Audit**：反射扫描 C# DTO/成员、schema 与 Python 字段名，对 `seed`、`rng`、`hash`、`guid`、`future`、`hidden`、`next_intent` 等关键词做白名单审计并记录理由；默认零豁免。
- **Seed 物理隔离**：训练/评估种子使用互斥数值域与独立清单，单元测试断言交集为空，评估清单不进入训练采样。

### 4.3 模型 / PPO / 显存
- Entity-Token Transformer：实体 token（手牌、牌堆多重集、敌人、遗物、能力、全局标量）+ 类型/槽位/ID embedding + 数值投影；`d_model=256`、4 层、4 头、FFN 4x，目标约 4.5M–5M 参数（落在 4M–12M）；`F.scaled_dot_product_attention`，训练/推理 `torch.amp.autocast("cuda", dtype=torch.bfloat16)`。
- 固定动作槽表 + 掩码：对非法动作 logits 置 `-inf`；C# 与 Python 对掩码做一致性校验；具体动作表在 Phase 1 Schema 冻结。
- PPO：GAE、clip surrogate、value loss、entropy bonus、梯度裁剪、AdamW、EMA 权重；JSONL + TensorBoard 日志。
- 显存：启动时 `torch.cuda.mem_get_info()` 取真实空闲显存，预算 = 75% × 空闲；设置进程显存上限并监控 `max_memory_allocated/reserved` 与 GPU 共享内存计数，接近上限即中止而非触发 WDDM 静默回退。当前查询时空闲 8755 MiB，对应预算约 6566 MiB，实际以训练启动时 `mem_get_info()` 为准。
- `--compile` 默认关闭；不执行 `pip install triton`。

### 4.4 Windows 工程约束
- 全部进程由 `spawn`/`subprocess.Popen` 拉起；入口置于 `if __name__ == "__main__":`；Worker 就绪前不初始化 CUDA。
- 阻塞式 socket 接收加超时，热路径无短 `time.sleep` 轮询；测速用 `time.perf_counter()`。
- Python 文本读写显式 `encoding="utf-8"`；二进制 fixture 用 `"rb"/"wb"`；路径用 `pathlib.Path`，C# 用 `Path.Combine`。
- Checkpoint：临时文件写入 + `os.replace` 原子替换；对文件占用做有限重试与退避。
- 建议初始 `--num-workers 4`，Phase 2 实测单 Worker RSS/CPU 后在 1–8 范围内自动调优（本机 20 逻辑线程、18.28 GB 空闲内存）。

## 5. 分阶段文件修改计划（当前均未创建）

```text
docs/PHASE0_RECON.md                      # 本文件（当前唯一新增）
schemas/observation_v1.json               # Phase 1：离线 schema/字段白名单（运行时不传 JSON）
src/Sts2Rl.Contracts/                     # Phase 1：二进制帧、DTO、编码器、排序与词表
  Sts2Rl.Contracts.csproj
  BinaryFrame.cs  ObservationDtos.cs  ObservationEncoder.cs  CanonicalSort.cs  SeedDomain.cs
src/Sts2Rl.GameMod/                       # Phase 2：官方 Mod 入口、游戏适配、动作执行、防孤儿
  Sts2Rl.GameMod.csproj  ModEntry.cs  GameBridgeServer.cs  FairPlayProjection.cs  ActionAdapter.cs  ParentWatchdog.cs
  (按需 mod manifest / 资源文件；确切清单在宿主 spike 确认)
tests/Sts2Rl.Tests/                       # Phase 1–2：xUnit 契约与集成测试
  Sts2Rl.Tests.csproj  InvarianceTests.cs  CanonicalDrawPileTests.cs  CanaryAuditTests.cs  SeedDomainTests.cs
python/pyproject.toml
python/sts2_rl/{__init__,protocol,observation,action_mask,seeds,env_client,workers,vram,model,ppo,checkpoint,logging_utils,train,eval}.py
python/tests/{test_protocol,test_hidden_state_invariance,test_canonical_draw_pile,test_canary_audit,test_seed_domain,test_model_masking,test_checkpoint_atomic}.py
scripts/{preflight_cuda,start_train,resume_train,evaluate,stop_workers}.ps1
artifacts/                                # 运行期生成：checkpoints、logs、eval（不入库）
```

## 6. 下一门禁

1. 用户修复/授权安装 .NET 9 SDK、Python 3.12、PyTorch cu128，并确认宿主采用“游戏无头 Worker + 官方 Mod 入口”（或在 Phase 2 先验证独立宿主可行性）。
2. 重跑 Phase 0：Python CUDA/Blackwell `sm_120`、`bf16` 真实 matmul+backward、`mem_get_info`，以及 `dotnet --list-sdks` 的 9.x 验证。
3. 全部通过后才开始 Phase 1，不在本阶段写任何业务代码。
