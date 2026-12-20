# SpireNet 19M 多人合作（Co-op）微调、自动驾驶与基准评估

本文档介绍仓库中新增的 **SpireNet 19M 多人合作（2P / 3P / 4P，全 6 角色 A10）** 强化学习微调、无人值守自动驾驶（Autopilot）、配对盲测评估及玩家端协同护栏机制。

> 相关权重、观测编码器与无头宿主衍生自 [YuuLuo/spirenet](https://github.com/YuuLuo/spirenet) 与 [YuuLuo/spire-advisor](https://github.com/YuuLuo/spire-advisor)（MIT License），详见 [THIRD_PARTY_NOTICES.md](../THIRD_PARTY_NOTICES.md)。

---

## 一、核心模块一览

| 模块 | 路径 | 职责 |
|---|---|---|
| **微调启动器** | `python/sts2_rl/spirenet_coop_finetune.py` | 复用 `third_party/spirenet` 异步 PPO 栈（`spire.train`），将 v2.1 EMA checkpoint 无损迁移至本地 v0.115.0 SpireHost 词表/目录，生成可训练种子权重（`model` + `ema` + 新 `optimizer`）并可选联动 TensorBoard 桥接。 |
| **自动驾驶监督器** | `python/sts2_rl/spirenet_coop_autopilot.py` | 围绕 `spire.train` 的无人值守闭环：通过原子写入 `sampling.json` 热更新 4 阶段课程、按周期在独立子进程中执行严格盲测评估、自动导出并门控部署 `COOP.snm`、进程崩溃/卡死看门狗及显存隔离。 |
| **6 专精配对盲测基准** | `python/sts2_rl/eval_coop_vs_specialists.py` | 在完全相同的评估种子与 4P A10 随机阵容上，按席位路由 6 个 SpireNet v2.1 专精模型作为对照基线（自动适配不同 `structured_obs` / `public_inputs_v2` 的帧结构）。 |
| **TensorBoard 桥接** | `python/sts2_rl/spirenet_tb_bridge.py` | 轻量零 PyTorch 写入器（`EventFileWriter`），实时尾部追踪 `metrics.jsonl`、`episodes.jsonl` 与 `autopilot_eval.jsonl`，输出与 `sts2_rl.train` 对齐的标签（含 4P A10 专用指标）。 |
| **Steam 好友状态** | `python/sts2_rl/steam_presence.py` | 兼容 SpireNet 运行日志（回退读取 `episodes.jsonl` 并过滤 `ep_source == "normal"`），以紧凑单行与标准 46 层分母（`均XX/46层`）展示训练进度。 |
| **联机让先护栏** | `src/Sts2Rl.Inference/CoopYieldGuard.cs` | 评估合作模型联合多席位概率，当队友有高优先级增益/减益/支援牌或药水待打时短暂暂停本地自动操作，并内置超时防死锁机制。 |
| **存档重载护栏** | `src/Sts2Rl.Inference/SaveLoadGuard.cs` | 检测单人及多人队友 Save & Load（SL）、战斗/房间重载、楼层回退与联机重同步，提供重载后稳定宽限期并保护因重载瞬时失败而被暂停的自动模式。 |

---

## 二、微调启动（`spirenet_coop_finetune.py`）

在 `D:\ss_ai-spirenet\python` 下运行：

```powershell
$env:PYTHONUTF8 = '1'; $env:PYTHONIOENCODING = 'utf-8'
$env:PYTHONPATH = 'D:\ss_ai-spirenet\python'

# 1. 仅生成配置与迁移后的可训练种子 checkpoint
python -m sts2_rl.spirenet_coop_finetune --prepare-only

# 2. 轻量档位（与其他后台 GPU 训练共存）
python -m sts2_rl.spirenet_coop_finetune --profile lite --run-name spirenet_coop_a10_all6

# 3. 独占工作站全速档位（单进程共享 CUDA 上下文 + Named Pipe + 双 CUDA Graphs）
python -m sts2_rl.spirenet_coop_finetune --profile full --run-name spirenet_coop_a10_all6
```

### 预设档位对比

| 参数 | `lite`（共存） | `full`（独占 12 GB VRAM） |
|---|---|---|
| `topology` / `actors` | `threads` / `1` | `threads` / `1`（避免 WDDM 跨进程抢占） |
| `envs_per_actor` | `16` | `50`（Windows Named Pipe `transport="pipe"`） |
| `max_batch` / `min_group` / `max_wait_ms` | `32` / `10` / `2.0` | `64` / `24` / `8.0` |
| `iteration_samples` / `minibatch` / `micro_batch` | `12288` / `1536` / `384` | `16384` / `4096` / `512` |
| `micro_tokens` | `8192` | `10240` |
| `use_graphs` / `cuda_graphs` | `True` / `False` | `True` / `True`（Actor + Learner 双图） |
| `token_buckets` | `[64, 128, 192, 256, 384, 512]` | `[64, 128, 192, 256, 384, 512]` |

常用 CLI 参数：
- `--init-checkpoint <path>`：初始 v2.1 EMA 权重（默认 `FOOL-S44f-v186154-ema.pt`）。
- `--run-name` / `--run-root`：运行名称与根目录（默认 `D:\ss_ai\artifacts\runs`）。
- `--ascension`：目标进阶等级（默认 `10`）。
- `--lr`：学习率（默认 `2.6e-5`）。
- `--max-updates` / `--duration`：按更新步数或墙钟时间上限停止。
- `--no-tb-bridge`：不自动拉起 `spirenet_tb_bridge` 子进程。

初始阵容课程 `COOP_2P_4P_ALL6_LINEUPS` 按权重对称覆盖全部 6 个角色：2P（50%）、3P（25%）、4P（25%）。

---

## 三、无人值守自动驾驶（`spirenet_coop_autopilot.py`）

```powershell
# 启动自动驾驶监督循环（默认 lite，空闲且可用内存 >= 13 GB 连续 3 分钟后自动升至 full）
python -m sts2_rl.spirenet_coop_autopilot --run-name spirenet_coop_a10_all6 --profile full

# 单次独立盲测子进程（严格评估种子域 >= 0x80000000）
python -m sts2_rl.spirenet_coop_autopilot --eval-only --checkpoint <path\to\latest.pt> --eval-games 24 --eval-workers 4
```

核心行为：
1. **4 阶段实时课程**（每 30s 由 `spire.train` 热重载 `sampling.json`）：
   - `bootstrap_a0_a5_a10`：A0/A5/A10 混合与全 6 角色高密度胜负信号冷启动。
   - `ramp_a5_a10_4p`：100% 4P 阵容（15 组互异 + 6 组重复角色），A5/A10 混合。
   - `master_a10_4p_random`：100% A10、100% 4P 随机阵容。
   - `hard_lineup_mining_100pct`：基于逆胜率动态加权挖掘薄弱 4P A10 阵容。
2. **显存隔离盲测与认证**：
   - 每 `--eval-every-updates`（默认 `240`）或 `--eval-interval-s`（默认 `14400s`）拉起短生命周期子进程执行贪心 EMA 盲测（默认 `24` 局），完成后立即释放显存。
   - 当 24 局盲测胜率达到 `>= 93%` 时自动升级为 50 局认证测试；达成 50/50（100%）后写入 `GOAL_ACHIEVED.json` 并优雅停止训练。
3. **`COOP.snm` 门控部署**：
   - 每次刷新最佳模型均导出 `best_COOP.snm` 至运行目录。
   - 仅当盲测胜率达到部署门槛（默认 `MIN_MOD_DEPLOY_WR = 0.45`，若存在 `specialist_4p_a10_baseline.json` 则为 `max(0.30, baseline_wr + 0.05)`）时，才同步部署到 `dist/Sts2AiAutoPlay/models/COOP.snm`。

---

## 四、6 专精配对盲测基线（`eval_coop_vs_specialists.py`）

用于在相同评估种子（`>= 0x80000000`）与随机 4P A10 阵容上评估 6 个单人 v2.1 专精模型组合的表现：

```powershell
python -m sts2_rl.eval_coop_vs_specialists --games 12 --workers 4 --device cpu
```

`PerSeatSpecialistPolicy` 会根据每个席位角色 ID 路由到对应专精模型，并自动裁剪帧尾表（`structured_obs` / `public_inputs_v2`），兼容混合特征版本的 v2.1 权重。

---

## 五、TensorBoard 桥接（`spirenet_tb_bridge.py`）

```powershell
# 持续监听并增量写入 <run_dir>/tb
python -m sts2_rl.spirenet_tb_bridge --run-dir D:\ss_ai\artifacts\runs\spirenet_coop_a10_all6

# 清理旧事件文件并从 JSONL 日志干净重建
python -m sts2_rl.spirenet_tb_bridge --run-dir D:\ss_ai\artifacts\runs\spirenet_coop_a10_all6 --rebuild --once
```

---

## 六、玩家端协同与容错护栏

- **Co-op Yield（`CoopYieldGuard.cs`）**：默认触发阈值为队友动作概率 `>= 0.20`（结束回合让先 `>= 0.25`）、领先比例 `>= 1.15`、超时上限 `6500ms`（避免 AFK 或分歧队友导致死锁）。
- **Save & Load 韧性（`SaveLoadGuard.cs`）**：整局重载默认宽限期 `1200ms`，战斗重载默认宽限期 `800ms`，防止半同步帧期间误操作。
- **发布策略**：Steam Workshop 默认可见性为 `friends_only`，打包产物随包分发 6 个 SpireNet v2.1 专精 `.snm` 权重；`COOP.snm` 需通过盲测胜率门控后才会自动部署。
