# Phase 1 观测协议与防泄漏契约

- 日期：2026-12-18
- 状态：**PASS（C# 7 项契约测试 + Python 46 项单元测试全部通过；未进入 Phase 2）**
- 锁定 SDK：`global.json` → `9.0.321`，`rollForward: latestFeature`，`allowPrerelease: false`。

## 1. Phase 0 门禁重跑结果（真实输出）

| 检查 | 结果 |
|---|---|
| `dotnet --version`（在 `D:\ss_ai`） | `9.0.321` |
| `py -3.12 --version` / `.venv\Scripts\python.exe` | `Python 3.12.10` |
| `torch.__version__` / `torch.version.cuda` | `2.11.0+cu128` / `12.8` |
| `torch.cuda.get_device_capability()` | `(12, 0)` |
| GPU / bf16 | `NVIDIA GeForce RTX 5070`，`is_bf16_supported=True` |
| `torch.cuda.mem_get_info()`（自检时） | 空闲 `11036.0 MiB` / 总 `12199.8 MiB`；75% 预算 `8277.0 MiB` |
| 真实 bf16 matmul + backward | 预热 3 次后 5 次计时中位 `0.326 ms`（首轮 14.77 s 为一次性 CUDA 冷加载）；梯度 dtype `bfloat16` 且有限 |
| autocast backward | `autocast_bf16_backward = PASS` |

## 2. 冻结的线协议（schema v1）

- Schema：`schemas/observation_v1.json`；Python：`python/sts2_rl/observation.py`、`protocol.py`；C#：`src/Sts2Rl.Contracts/Observation/`。
- 帧：`magic[4]="S2RL" | protocol_version:u16=1 | header_flags:u16=0 | payload_len:u32 | payload`，全部小端；最大 payload `65536`。
- Payload 顺序：`summary | player | combat | map | choices`；数组前置 `u16` 元素数；字段顺序严格按 schema。
- 规范排序与重映射：
  - 手牌保留 UI 顺序；敌方保留 UI 槽位顺序；选项保留 UI 顺序。
  - 抽牌堆只保留 `(card_id, upgrade_level, count)` 多重集：按 `(card_id, upgrade_level)` 合并、升序排序；总张数上限 1024，条目上限 256；顺序被丢弃。
  - 弃牌堆 / 消耗堆按 `card_key`（12 字段数值元组）升序排序；能力与遗物按数值键排序。
  - 地图节点按 `(row, col, kind, visited)` 排序，边与 `current_node` 重映射到新局部索引；边去重并排序；坐标 `(col,row)` 不得重复。
  - 所有实体只使用当前帧规范局部索引或版本化数值 ID；协议无字符串字段、无内部对象标识、无哈希/GUID。
  - `VisibleIntentKind.Unknown` 强制将 `damage/hits/block` 归零；非未知意图仅保留 UI 可见数值。
- 种子隔离（位于观测面之外）：`schemas/seed_domains_v1.json`、`src/Sts2Rl.Contracts/Seeding/SeedRules.cs`、`python/sts2_rl/seeds.py`。
  - Training：`[0, 0x7FFFFFFF]`；Evaluation：`[0x80000000, 0xFFFFFFFF]`；由最高位物理隔离，默认评估集大小 256。

## 3. 动作空间与特征/模型契约

- 动作空间（schema 常量，C# 侧在 Phase 2 为最终权威）：
  - 0：结束回合 / 确认；`1..130`：出牌（10 手牌槽 × 13 目标槽）；`131..286`：用药水（12 槽 × 13）；`287..414`：选择选项（128 槽）。
  - 目标槽 0 表示无显式目标；敌方目标为 `1 + enemy_local_index`。
  - 当前 Python schema 派生掩码对药水仅开放目标槽 0（schema 未编码药水目标类型）；Phase 2 接入真实 C# 动作适配器后必须做掩码一致性比对。
- 特征提取：`python/sts2_rl/features.py`，9 种实体 token（玩家、卡牌、抽牌条目、敌人、能力、遗物、选项、地图节点、药水），40 维确定性数值特征，最多 512 token；超限抛出 `FeatureLimitError`。
- 模型：`python/sts2_rl/model.py`，`EntityTokenTransformer`：
  - `d_model=256`、4 层、4 头、`ffn_dim=1536`、`feature_dim=40`、`n_token_types=9`、`action_dim=415`、`max_seq_len=512`；
  - 真实参数量 **4,460,960**（4M–12M 预算内）；
  - Actor/Critic 共享同一 trunk 与 pooled 表示，仅 heads 分离；非法动作 logits 由 `action_mask` 置 `-inf`；
  - 注意力使用 `F.scaled_dot_product_attention`；`--compile` 未启用、未安装 Triton；bf16 autocast / 显存 75% 预算在 Phase 3 训练封装落地。

## 4. 测试覆盖（真实执行）

| 测试 | 断言 |
|---|---|
| C# `hidden_state_invariance` + Python `test_hidden_state_invariance_*` | 两组世界（不同 RNG 种子、不同抽牌顺序、未揭示事件 501/999、未来掉落 701/888）→ C# 帧、Python 帧、特征字节、输入 Tensor、最终 logits/value Tensor 全部逐位一致；可见 HP 变更正向对照逐层改变 |
| C# `canonical_draw_pile_100_shuffles` + Python `test_canonical_draw_pile_100_shuffles_zero_change` | 100 次随机打乱含重复条目的抽牌堆，编码字节零变化；可见多重集变化正向对照改变字节 |
| C# `canary_field_audit` + Python `test_production_observation_surface_has_zero_suspicious_names` | 反射审计 Contracts 观测面 + Python dataclass/enum/特征列；零可疑字段、零豁免；`NextMoveId/RngState/HiddenEventId/...` 阳性对照全部命中 |
| `test_seed*` | 边界值、越界拒绝、训练/评估清单 4096 vs 256 交集为空、schema 对齐 |
| `test_protocol` / `test_observation_contract` | 帧头/长度/版本/截断错误、schema 与 dataclass/枚举/常量对齐、未知意图归零、地图重映射、上限校验、编解码往返 |
| `test_action_mask` | 合法目标槽、选项/非战斗掩码、52 字节位打包、越界拒绝 |
| `test_model` | 参数量、SDPA、共享 trunk、动作掩码 `-inf`、确定性输出、padding 截断等价、PPO 风格反向梯度有限 |

复现命令（PowerShell 7）：

```powershell
$env:PYTHONUTF8 = '1'; $env:PYTHONIOENCODING = 'utf-8'
& 'D:\ss_ai\.venv\Scripts\python.exe' -m pytest -q   # cwd: D:\ss_ai\python

$env:DOTNET_NOLOGO = '1'; $env:DOTNET_CLI_TELEMETRY_OPTOUT = '1'
dotnet run --project 'tests\Sts2Rl.Tests\Sts2Rl.Tests.csproj' --configuration Release
```

## 5. 下一阶段（Phase 2）硬门禁

1. 在 `SlayTheSpire2.exe --headless` 中用官方 Mod 入口加载桥接 Mod，隔离目录加载 Mod、用户数据与存档；不向游戏安装目录或个人存档写入任何内容。
2. 验证无弹窗、无 Steam 冲突地并行拉起至少 4 个 headless Worker，不改写 Steam 存档/云同步。
3. 测量单 Worker `WorkingSet64`、内存上限与战斗演出可跳过的吞吐；如隔离/多开/吞吐不可绕过则立即停下汇报数据。
4. 用真实 `RunState`/`CombatState` 导出器重新执行 Hidden-State Invariance、Canary、C#/Python 帧一致性和权威动作掩码比对。
5. 进程防孤儿：stdin EOF + 父 PID 监控 + Windows Job Object kill-on-close；父进程被终止后不得残留 Worker。
