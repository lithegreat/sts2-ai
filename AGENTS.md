# AGENTS.md

本文件面向在本仓库工作的 AI 编程代理，采用**渐进式披露（Progressive Disclosure）**组织：
- **第 0 层（常驻必读）**：不可违背的系统不变量与核心验证命令。
- **第 1 层（按任务路由）**：根据当前任务定位需要深入的模块，避免无关上下文加载。
- **第 2 层（按需深读）**：仅在修改对应子系统前，按指引阅读 Schema、契约文档与专项测试。

---

## 第 0 层：核心不变量（Always-On）

在任何改动中都必须满足以下硬约束：

1. **严格 POMDP（零隐藏状态泄漏）**
   - 观测只允许包含玩家 UI 可见的白名单字段；Actor 与 Critic 必须共享同一份观测输入。
   - 严禁序列化或泄露 `Rng`、种子、抽牌堆顺序、未揭示事件、未来掉落、怪物 `NextMove` 内部状态或对象哈希/GUID。
   - 抽牌堆必须规范化为按 `(card_id, upgrade_level)` 合并排序的多重集；`Unknown` 意图必须将数值归零。
2. **C# / Python 契约强一致**
   - 凡涉及观测字段、二进制线协议、动作空间、特征或推理权重格式（`.s2m`）的修改，必须同时保持 `schemas/`、`src/Sts2Rl.Contracts/`、`src/Sts2Rl.Inference/` 与 `python/sts2_rl/` 一致，并通过跨端一致性测试。
3. **种子域物理隔离**
   - 训练种子 `[0, 0x7FFFFFFF]` 与评估种子 `[0x80000000, 0xFFFFFFFF]` 严格互斥；评估集不得进入训练采样。
4. **运行环境与安全边界**
   - Windows 11 原生环境，PowerShell 7，使用 Windows 路径分隔符；.NET SDK 锁定为 `global.json` 中的 `9.0.321`。
   - 严禁向游戏原始安装目录或用户个人 Steam 存档写入任何测试/训练文件；无头 Worker 必须使用隔离目录并具备防孤儿机制。
5. **文档与代码同步**
   - 凡新增模块、改动架构/协议/特征维度、增删 CLI 参数或变更用户可见行为，必须在同一任务中及时更新 `README.md`、`docs/GUIDE.md` 与 `AGENTS.md`（保持 `AGENTS.md` 渐进式披露的精简结构）；引入独立新子系统时应补充相应文档并在 `README.md` 建立索引。
   - 凡玩家端 Mod（`Sts2Rl.PlayerMod` / `Sts2Rl.Inference` / `Sts2Rl.SpireObs` 或内置模型胜率）有功能或表现改变，必须在同一任务中同步更新创意工坊描述（`src/Sts2Rl.PlayerMod/workshop/description.txt` 与 `src/Sts2Rl.PlayerMod/workshop/i18n/` 下全部语言文件），并在需要时通过 `scripts/sync_workshop_i18n.ps1` 校验/同步。
6. **原子化 Git 提交**
   - 每次提交只包含一个逻辑完整、可独立回滚的变更（例如功能实现、缺陷修复、文档更新各自独立提交），严禁把不相关的改动或未完成的实验性修改混入同一提交；提交前确认 `git status` 与 `git diff` 干净准确。

### 核心验证命令

```powershell
# Python 测试（cwd: D:\ss_ai\python）
$env:PYTHONUTF8 = '1'; $env:PYTHONIOENCODING = 'utf-8'
& 'D:\ss_ai\.venv\Scripts\python.exe' -m pytest -q

# C# 契约测试（cwd: D:\ss_ai）
$env:DOTNET_NOLOGO = '1'; $env:DOTNET_CLI_TELEMETRY_OPTOUT = '1'
dotnet run --project 'tests\Sts2Rl.Tests\Sts2Rl.Tests.csproj' --configuration Release
```

---

## 第 1 层：按任务路由（Task Routing）

仅根据你的当前任务阅读对应行所列的入口文件，无需通读全仓：

| 任务领域 | 关注目录 / 核心入口 | 修改前必读（第 2 层） | 最小验证范围 |
|---|---|---|---|
| **观测协议 / 线协议 / 动作空间** | `schemas/`、`src/Sts2Rl.Contracts/`（`ObservationCanonicalizer*.cs`）、`python/sts2_rl/observation/`（`types.py`、`canonical.py`、`codec.py`）、`protocol.py`、`action_mask.py` | `schemas/observation_v4.json`、`schemas/canary_allowlist.json` | C# `Sts2Rl.Tests` + `pytest tests/test_observation_contract.py tests/test_protocol.py tests/test_action_mask.py tests/test_hidden_state_invariance.py tests/test_canonical_draw_pile.py tests/test_canary_audit.py` |
| **游戏状态提取 / 无头 Worker** | `src/Sts2Rl.GameCore/`（含 `SharedGameProjection.cs` 与 `FairPlayProjector*.cs`）、`src/Sts2Rl.HeadlessHost/`（`HeadlessProjector*.cs`、`BridgeServer*.cs`）、`src/Sts2Rl.Bridge/`（`BridgeMod*.cs`、`FullRunHarness*.cs`、`TrainingSpeedPatches.cs`，严禁引入 `Sts2AiAutoPlay`）、`python/sts2_rl/env_client.py`、`vec_env/`、`runtime_isolation/` | `src/Sts2Rl.GameCore/SharedGameProjection.cs`、`FairPlayProjector.cs` 与 `sts2.dll` 实际元数据 | `dotnet build src/Sts2Rl.HeadlessHost/Sts2Rl.HeadlessHost.csproj -c Debug` + `dotnet build src/Sts2Rl.Bridge/Sts2Rl.Bridge.csproj -c Release` + `pytest tests/test_env_client.py tests/test_vec_env_and_eval.py` |
| **模型 / 特征 / PPO 训练与评估** | `python/sts2_rl/features/`（100 维 CALC/DAG/FORECAST/v4 特征，战斗态仅保留当前 `MapNode` 并省略冗余 `MasterDeck`）、`model.py` + `model_config.py`（`4m/5m/12m/19m` + HL-Gauss 51-bin 与标量热迁移）、`ppo/`（含 `uniform_kl_by_screen`、`GpuSampleBlock` 零拷贝直传、`BucketedTrainStepGraph`、大逻辑 Minibatch 梯度累积与 `EpisodeGatedRolloutBuffer`）、`actor_pool.py`（多进程异步 Actor-Learner，EMA 权重发布）、`spirenet_coop_finetune.py` / `spirenet_coop_autopilot.py` / `eval_coop_vs_specialists.py` / `spirenet_tb_bridge.py`（见 `docs/SPIRENET_COOP.md`）、`reward.py`、`train/`（含 `--recipe spirenet`）、`eval/`（含 `--panel`/`--compare` 配对评估）、`seeds.py`、`curriculum.py`、`kickstart.py`、`spirenet_teacher.py`（跨架构 SpireNet v2.1 老师在线双帧蒸馏）、`watchdog.py`、`entity_priors.py`、`steam_presence.py`（支持 SpireNet JSONL 回退与 `均XX/46层`）、`schemas/entity_priors_v1.json` | `schemas/observation_v4.json`、`schemas/seed_domains_v1.json` | `pytest tests/test_model.py tests/test_training_pipeline.py tests/test_ppo_advanced.py tests/test_seeds.py` |
| **纯 .NET 推理引擎 / 模型导出** | `src/Sts2Rl.Inference/`（`FeatureSequence.cs`、`MapTopologyAnalyzer.cs`、`FeatureExtractor.cs`、`TensorOps.cs`、`S2AiModel*.cs`、`SpireNet/`、`NativeFeaturePayload.cs`、`PlayerUxGuard.cs`、`ActionStabilityGuard.cs`、`CoopYieldGuard.cs`、`SaveLoadGuard.cs`、`CharacterModelResolver.cs`、`HudPreferences.cs`）、`python/sts2_rl/export_model.py`、`export_spirenet.py` | 对应权重格式实现与 `python/tests/test_inference_parity.py`、`test_spirenet_parity.py` | `dotnet build src/Sts2Rl.Inference/Sts2Rl.Inference.csproj -c Release` + `pytest tests/test_inference_parity.py tests/test_spirenet_parity.py` |
| **玩家端 Mod（HUD / 自动游玩）** | `src/Sts2Rl.PlayerMod/`（`PlayerAiMod*.cs`、`AiModOverlay.cs`、`HudTheme.cs`、`HudStrings.cs`、`ActionFormatter.cs`、`workshop/` 默认 `friends_only`）、`src/Sts2Rl.SpireObs/`（含 `SpireUiAnchors.cs` 悬浮角标与 `DrawKnowledgeTracker.cs`）、`scripts/package_player_mod.ps1` | `scripts/package_player_mod.ps1`（产物清单、PE 自检与安装布局） | `dotnet build src/Sts2Rl.PlayerMod/Sts2AiAutoPlay.csproj -c Release` |
| **静态词表导出** | `src/Sts2Rl.VocabExporter/`、`schemas/vocab_v1.json`、`python/sts2_rl/vocab.py` | `schemas/vocab_v1.json` | `pytest tests/test_vocab.py` |

---

## 第 2 层：按需深读指引（On-Demand Deep Context）

只有在触及以下边界时，才加载对应深层文档：

- **查 `sts2.dll` API 与宿主约束**：直接核对本地程序集元数据或反编译源码，未核实的 API 不要凭空假设。
- **改观测字段、防泄漏规则或 Canary 审计**：阅读 `schemas/observation_v4.json` 与 `schemas/canary_allowlist.json`。新增任何字段前，先确认不会触发 Canary 关键词或破坏 Hidden-State Invariance。
- **改模型结构或特征维度**：检查 `python/sts2_rl/features/`、`model.py`、`model_config.py`、`export_model.py` 与 `src/Sts2Rl.Inference/` 的同步关系，确保 `test_inference_parity.py` 通过。
- **新增或修改测试**：优先在现有测试文件中补充最小聚焦用例；不要生成临时规划 Markdown 文件，并在任务结束前清理临时产物。
