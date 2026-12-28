# SpireNet 19M 多人合作（Co-op）微调、自动驾驶与基准评估

本文档介绍仓库中新增的 **SpireNet 19M 多人合作（2P / 3P / 4P，全 6 角色 A10）** 强化学习微调、无人值守自动驾驶（Autopilot）、配对盲测评估及玩家端协同护栏机制。

> 相关权重、观测编码器与无头宿主衍生自 [YuuLuo/spirenet](https://github.com/YuuLuo/spirenet) 与 [YuuLuo/spire-advisor](https://github.com/YuuLuo/spire-advisor)（MIT License），详见 [THIRD_PARTY_NOTICES.md](../THIRD_PARTY_NOTICES.md)。

---

## 一、核心模块一览

| 模块 | 路径 | 职责 |
|---|---|---|
| **三层声明式配置与留档** | `configs/coop/{hardware,rewards,policy}/`、`python/sts2_rl/coop_config.py` | 将硬件天花板、按阶段冻结的奖励契约与 PPO 探索策略解耦为 JSON 预设，支持 `--override` 严格覆写与 `manifest.json` / `config_history.jsonl` 自动留档。 |
| **零重启热更新与闭环控制** | `python/sts2_rl/runtime_overrides.py` | 提供带硬边界校验的 `runtime_overrides.json` 热加载通道（支持 CLI 手调与 `autopilot` 4 个有界闭环控制器：战斗温度 / 宏观屏幕熵护栏 / 有效样本率 / 胜率阶段调度），无需重启 `SpireHost` 或重抓 CUDA Graph。 |
| **微调启动器** | `python/sts2_rl/spirenet_coop_finetune.py` | 复用 `third_party/spirenet` 异步 PPO 栈（`spire.train`），支持 `--v22-graft` 零冷启动手术嫁接（无损保留 224 主干张量 + 挂载全部 8 个 `v2.2` 共享模块与 `coop_control_v1/v2` 多人协同控制模块，`rf=134216475`）、`--graft-coop-control` / `--graft-modules` / `--graft-all-roles`（支持 `--warm-graft` 从 v2.2 6 角色专精权重热初始化全部角色控制模块，完整保留权重/EMA/AdamW 状态）、`--swa-checkpoints` 窄窗 SWA 权平均、独立 `coop_control_lr_mult` / `role_control_lr_mult` 参数组与三层预设组合（含 `2p_a10_fork_polish` 中后期 Boss 分叉精修预设）。 |
| **多人专精控制模块（`coop_control_v1` / `coop_control_v2`）** | `third_party/spirenet/py/spire/coop_control_v1.py`、`coop_control_v2.py`、`src/Sts2Rl.Inference/SpireNet/SpireNetModel.V22Coop.cs` | 零初始化残差模块：`v1`（4 分支：43 张 `MultiplayerOnly` 牌与出牌时序 + 席位承伤/致死/能量 + 敌人多人易伤/复读 Power + 火堆 `MEND` 救队友）+ `v2`（2 分支：基于公开 `Table.VARS` 的精确救活判定、`INTERCEPT` 双活判定、全队集火斩杀及 `FLANKING`/`KNOCKDOWN`/`TAG_TEAM`/`BELIEVE_IN_YOU` 翻转斩杀标志），单人局精确 `0.0` 短路，PyTorch 与纯 .NET 9 `.snm` 数值对齐 `< 5e-5`。 |
| **自动驾驶监督器** | `python/sts2_rl/spirenet_coop_autopilot.py` | 围绕 `spire.train` 的无人值守闭环：通过原子写入 `sampling.json` 热更新 4 阶段课程与 2P 极弱阵容定向 A8 桥梁（`lineup_ascensions`）、按周期在独立子进程中执行严格盲测评估（支持 `--eval-pause-trainer` 独占 GPU/CPU 极速零争抢评估与 `--eval-device`）、自动导出 `best_COOP.snm` 并更新发布清单、进程崩溃/卡死看门狗及显存隔离。 |
| **6 专精配对盲测基准** | `python/sts2_rl/eval_coop_vs_specialists.py` | 在 autopilot 固定面板上，将按席位路由的 6 个 SpireNet v2.2 专精模型与合作 checkpoint 逐局配对比较（见第四节）。 |
| **训练 A/B 与吞吐对比** | `python/sts2_rl/train_ab.py` | 从同一 checkpoint 逐个运行只改指定键的变体，汇总吞吐、显存、采样胜率与可选盲测（见第四节）。 |
| **联机胜率 / 层数输出头重训** | `python/sts2_rl/coop_outcome_heads.py`、`coop_outcome_monitor.py` | 冻结网络只训练 `aux_head`，并提供进度与达标监控（见第七节）。 |
| **实时训练作战大屏** | `python/sts2_rl/coop_monitor.py` | 零外部依赖本地中文 Web 监控（默认 `http://127.0.0.1:8765`，每 5 秒自动刷新），同时兼容 2P / 3P / 4P / 混合训练：展示离目标胜率进度条、冷编译/训练/盲测状态与倒计时、红绿灯健康体检、6×6 双人热力图、全人数 6 角色胜率与最强/最弱阵容榜、爬塔生存漏斗、头号杀手 Boss 榜、盲测趋势及实时战报流。 |
| **TensorBoard 桥接** | `python/sts2_rl/spirenet_tb_bridge.py` | 轻量零 PyTorch 写入器（`EventFileWriter`），实时尾部追踪 `metrics.jsonl`、`episodes.jsonl` 与 `autopilot_eval.jsonl`，输出与 `sts2_rl.train` 对齐的标签（含 4P A10 专用指标）。 |
| **Steam 好友状态** | `python/sts2_rl/steam_presence.py` | 兼容 SpireNet 运行日志（回退读取 `episodes.jsonl` 并过滤 `ep_source == "normal"`），以紧凑单行与标准 46 层分母（`均XX/46层`）展示训练进度。 |
| **联机让先护栏** | `src/Sts2Rl.Inference/CoopYieldGuard.cs` | 评估合作模型联合多席位概率，当队友有高优先级增益/减益/支援牌或药水待打时短暂暂停本地自动操作，并内置超时防死锁机制。 |
| **存档重载护栏** | `src/Sts2Rl.Inference/SaveLoadGuard.cs` | 检测单人及多人队友 Save & Load（SL）、战斗/房间重载、楼层回退与联机重同步，提供重载后稳定宽限期并保护因重载瞬时失败而被暂停的自动模式。 |

---

## 二、微调启动（`spirenet_coop_finetune.py`）

激活 `.venv` 后，在仓库的 `python/` 目录下运行（本节及后续命令相同；Windows 下建议设置 `PYTHONUTF8=1`）：

```bash
# 1. 仅生成配置与迁移后的可训练种子 checkpoint
python -m sts2_rl.spirenet_coop_finetune --prepare-only

# 2. 轻量档位（与其他后台 GPU 训练共存）
python -m sts2_rl.spirenet_coop_finetune --profile lite --run-name spirenet_coop_a10_all6

# 3. 独占工作站全速档位（混合 2P/3P/4P，单进程共享 CUDA 上下文 + Named Pipe + 双 CUDA Graphs）
python -m sts2_rl.spirenet_coop_finetune --profile full --run-name spirenet_coop_a10_all6

# 4. 纯 2P A10 专用高速档位（64 Named Pipe workers / micro_tokens=6144）
python -m sts2_rl.spirenet_coop_finetune --profile full_2p --run-name spirenet_coop_2p_a10_all6

# 5. WSL2 / Linux 2P A10 极速档位（28 GB WSL 内存上限下 76 个 1 核低抖动 Linux epoll 宿主 + online 采样 + 席位缩放熵 + POSIX midrun_fork 24–40 层分叉 / rare_fork / 兄弟局 RLOO 聚簇 + state_only 高置信过滤 + 双 CUDA Graphs）
python -m sts2_rl.spirenet_coop_finetune --profile full_2p_wsl --run-name spirenet_coop_2p_v22_a10_all6

# 6. 推荐：基于 SpireNet-Universal 的统一多人（2P/3P/4P → 单一 COOP.snm）WSL2 续训档位（`threads` 零 Swap 共享编译缓存拓扑 + 48 个 1 核低抖动 Linux `epoll` 宿主 + `24576` 步长 / `ring=65536` / `max_pending_steps=4096` + `micro_tokens=8192` + `cuda_mem_fraction=0.80` + `max_actor_graphs=64` + 废弃 CUDA Graph 池自动回收，稳守 12 GB WDDM 显存安全线；`focus_2p` 按实际决策步数归一化配额 ~72% 2P / 14% 3P / 14% 4P 步数（自动按实测单局步数反算局数权重）并硬守 3P ≥ 88% / 4P ≥ 92% 不退化；Act 1 Boss 14+ 种子重放与 30–44 层 Act 2/3 Boss 分叉 + RLOO；`autopilot` 内置 WDDM 换页/Swap/吞吐退化看门狗与 `seat_distil` 横盘自动退场）
python -m sts2_rl.spirenet_coop_finetune --profile full_universal_wsl --run-name spirenet_coop_universal_a10_all6

# 7. 纯 2P 专用（输出独立 COOP_2P.snm）基于 SpireNet-Universal 的 WSL2 续训档位
python -m sts2_rl.spirenet_coop_finetune --profile full_2p_universal_wsl --run-name spirenet_coop_2p_universal_a10_all6
```

`full_2p_wsl` 使用 `76` 个 1 核低内存低 GC 抖动宿主（`configs/coop/hosts/linux_search_lowmem_1c.toml`），在 Linux 下通过单线程 `epoll`（`PosixPipeMux`，`transport="pipe"`）取代 stdio 读线程并兼容 POSIX `midrun_fork`，配合 `threads` 模式的零磁盘 `InMemoryWeightBridge` 内存权重同步、`RolloutStore.add_batch` 批量记录与 RLOO 兄弟分叉聚簇抽样，`max_batch=64`、`min_group=28`。WSL 用户需在 Windows 用户目录的 `.wslconfig` 设置 `[wsl2] memory=28GB`，并在计划中的 WSL 重启后启动或恢复训练；重启前仍受原内存上限约束，不要在运行中强行关闭 WSL。

该档位用 `torch.compile` 分模块编译 Actor 与 Learner 的前向（`actor_compile` / `compile`），再由 CUDA Graph 重放。编译产物缓存在 `artifacts/torch_compile_cache/`（可用 `TORCHINDUCTOR_CACHE_DIR` 覆盖）；缓存为空时首次启动约 30 分钟没有训练进度，这是正常现象，不要删除该目录。

### 预设档位对比

| 参数 | `lite`（共存） | `full`（独占 12 GB VRAM） | `full_2p`（纯 2P 独占 12 GB VRAM） | `full_2p_wsl`（WSL2 2P，28 GB 内存上限） |
|---|---|---|---|---|
| `topology` / `actors` | `threads` / `1` | `threads` / `1`（避免 WDDM 跨进程抢占） | `threads` / `1` | `threads` / `1` |
| `envs_per_actor` | `16` | `58`（Windows Named Pipe `transport="pipe"`） | `64`（Named Pipe，避开 >10.5 GB WDDM 降速） | `76`（1 核低抖动 Linux `epoll` `transport="pipe"`） |
| `max_batch` / `min_group` / `max_wait_ms` | `32` / `10` / `2.0` | `64` / `24` / `8.0` | `64` / `28` / `10.0`（合并更大 Actor batch 摊薄多控制模块推理开销） | `64` / `28` / `10.0` |
| `iteration_samples` / `minibatch` / `micro_batch` | `12288` / `1536` / `384` | `16384` / `4096` / `512` | `16384` / `4096` / `512`（降低 `staleness_mean` 与梯度方差） | `16384` / `4096` / `512` |
| `micro_tokens` | `8192` | `10240` | `6144`（6 控制模块下将峰值显存压稳在 `~9.1 GB`，避免 WDDM 抖动） | `10240` |
| `use_graphs` / `cuda_graphs` | `True` / `False` | `True` / `True`（Actor + Learner 双图） | `True` / `True`（约 14–16 张图） | `True` / `True` |
| `combat_temperature` / `ent_coef` | `0.96` / `2e-4` | `0.96` / `2e-4` | `0.85` / `2.5e-4`（`default_lr=1.5e-5`、全网统一 `1.0x` 精修、`potion_exploration=0.0`） | `0.75` / `1.8e-4`（`acting_weights=online` + `ent_coef_seat_scaled=true` + `confident_keep=0.45` + `role_control_lr_mult=2.0`，EMA=0.992 专用于盲测与导出） |
| `rollout.max_pending_steps` | `4096` | `4096` | `4096`（覆盖全部 2P/4P 完整胜局，零 `win`/`floors` 强制截断） | `4096` |
| `shaping_fade_updates` | `300` | `300` | `120`（保留前 120 步 Boss/楼层引导后再退火至 `0.10x`） | `120` |
| `hard_case`（`p_hard` / `max_replays`） | `0.30` / `3` | `0.30` / `3` | `0.16` / `2`（Windows 原生 `seed_min_floor=28` + `seed_floor_priority=True`，专攻 Act 2 末 / Act 3 Boss 惜败局） | `0.25` / `3`（`mixed`：`p_fork=0.85`，24–40 层分叉 + `rare_fork_prob=0.05` + `rloo_alpha=0.5`） |
| `token_buckets` | `[64, 128, 192, 256, 384, 512]` | `[64, 128, 192, 256, 384, 512]` | `[64, 128, 192, 256, 384, 512]` | `[64, 128, 192, 256, 384, 512]` |

公共默认调优：
- `kl_lr_target = 0.0065`、`confident_tau = 0.95`、`confident_keep = 0.20`（减少高置信度样本丢弃，提升有效吞吐）。
- `ent_coef_by_kind`（严格对齐 `spire.schema.Kind`：`1=MAP`、`5=CARD_REWARD`、`6=EVENT`、`7=SHOP`、`8=REST`）：默认 `[[6, 0.006], [5, 0.006], [7, 0.003], [1, 0.004], [8, 0.003]]`；`full_2p` 提升至 `[[6, 0.008], [5, 0.008], [7, 0.004], [1, 0.006], [8, 0.004]]` 并为 `COMBAT`（kind 2）增加温和 `uniform_kl` 护栏（`0.0002`），防止战斗与宏观探索过早冻结。
- `exploration_by_kind`：默认 `[[6, 0.025], [5, 0.025], [7, 0.012], [1, 0.025], [8, 0.010]]`；`full_2p` 上调为 `[[6, 0.025], [5, 0.028], [7, 0.018], [1, 0.030], [8, 0.015]]` 并在未显式指定 `--init-checkpoint` 时自动优先从 `best_coop_4p_a10.pt` 热启动。

常用 CLI 参数：
- `--init-checkpoint <path>`：初始权重（`full_2p` 默认优先 `best_coop_4p_a10.pt`）。
- `--v22-graft`：零冷启动手术嫁接全部 8 个 `v2.2` 共享模块 + `coop_control_v1/v2`（`rf=134216475`）。
- `--graft-coop-control` / `--graft-modules <csv>` / `--graft-all-roles`：对 `<run_dir>/ckpt/latest.pt` 无损追加控制模块（覆盖 `coop_control_v1/v2` 与全 6 角色 v2.2 控制模块 `necro_control_v1/v2`、`silent_control_v1/v2`、`regent_control_v1`、`orb_control_v1`、`defect_detail_v1`、`ironclad_control_v1/v2`、`fool_mech`、`fool_control_v1`），完整保留已有权重、EMA 与 AdamW 动量；配合 `--warm-graft`（可选 `--warm-from-dir` 与 `--warm-out-scale`）可从 v2.2 单人专精权重热初始化特征提取层。
- `--swa-checkpoints <p1> <p2> ... --swa-out <dst>`：对窄窗内多个兼容里程碑 checkpoint 做 SWA 权平均（保留最新元数据信封）。
- `--hw-preset` / `--reward-preset` / `--policy-preset` / `--override key.path=val`：三层预设组合与严格点路径覆写（高胜率冲刺可选 `--policy-preset 2p_a10_fork_polish`）。

### 全 6 角色控制模块热嫁接与窄窗 SWA 示例

```bash
# 将剩余角色控制模块从 v2.2 单人专精权重热嫁接到既有合作 checkpoint（自动备份原权重、保留 EMA 与 AdamW 动量，warm-out-scale=0.0 保证 Step-0 零误差）
python -m sts2_rl.spirenet_coop_finetune --run-name spirenet_coop_2p_v22_a10_all6 \
    --graft-all-roles --warm-graft --warm-out-scale 0.0

# 对末端低 LR 同盆地内 4–8 个兼容里程碑 checkpoint 做窄窗 SWA 权平均
python -m sts2_rl.spirenet_coop_finetune \
    --swa-checkpoints ../artifacts/runs/<run>/ckpt/u007220.pt ../artifacts/runs/<run>/ckpt/u007342.pt \
    --swa-out ../artifacts/runs/<run>/ckpt/swa_latest.pt
```

### 运行中零重启安全热调参（`runtime_overrides.json`）

```bash
# 无需重启 SpireHost / CUDA Graph，带硬边界校验 + config_history.jsonl 审计留痕
python -m sts2_rl.runtime_overrides --run-dir ../artifacts/runs/spirenet_coop_2p_v22_a10_all6 \
    --set combat_temperature=0.75 --set role_control_lr_mult=1.0 \
    --reason "anneal role_control_lr_mult after warm-graft opening"
```

> 注：`rewards.*` 与网络/词表结构字段被白名单严格禁止热改，以保护 Value Head 标定；如需修改奖励，请通过 `--reward-preset` 开启新的 Phase 接力微调。

### 配置留档：试参数不必提交

每次生成训练配置时，运行目录会留下 `configs/<config_hash>.json`（合并后的完整配置）和 `configs/diff-<hash>.patch`（当时未提交的改动，有改动才写；不含未跟踪文件和子模块），`manifest.json` 与 `config_history.jsonl` 记录对应路径。因此只需在结论明确时提交（评估确认变好、模型要发布、训练阶段切换）。临时实验配置可放在 `artifacts/experiments/`（不受 Git 跟踪），用 `--policy-preset <路径>` 指定。
- `--run-name` / `--run-root`：运行名称与根目录（默认仓库内的 `artifacts/runs`）。
- `--ascension`：目标进阶等级（默认 `10`）。
- `--lr`：学习率（默认 `2.6e-5`）。
- `--max-updates` / `--duration`：按更新步数或墙钟时间上限停止。
- `--no-tb-bridge`：不自动拉起 `spirenet_tb_bridge` 子进程。

初始阵容课程 `COOP_2P_4P_ALL6_LINEUPS` 按权重对称覆盖全部 6 个角色：2P（50%）、3P（25%）、4P（25%）。

---

## 三、无人值守自动驾驶（`spirenet_coop_autopilot.py`）

```powershell
# 启动混合 2P/3P/4P 自动驾驶监督循环（默认 --party-mode mixed；默认 lite，空闲且可用内存 >= 13 GB 连续 3 分钟后自动升至 full）
python -m sts2_rl.spirenet_coop_autopilot --run-name spirenet_coop_a10_all6 --profile full

# 启动纯 2P A10 专用自动驾驶（输出 best_coop_2p_a10.pt 与 COOP_2P.snm）
python -m sts2_rl.spirenet_coop_autopilot --run-name spirenet_coop_2p_a10_all6 --profile full_2p --party-mode 2p

# 单次独立盲测子进程（评估抽样器种子取自评估域 >= 0x80000000，支持 --party-mode {mixed,2p,4p}）
python -m sts2_rl.spirenet_coop_autopilot --eval-only --party-mode mixed --checkpoint <path\to\latest.pt> --eval-games 48 --eval-workers 4
```

核心行为：
1. **4 阶段实时课程**（每 30s 由 `spire.train` 热重载 `sampling.json`）：
   - `bootstrap_a0_a5_a10`：A0/A5/A10 混合与全 6 角色高密度胜负信号冷启动。
   - `ramp_a5_a10_4p`：100% 4P 阵容（15 组互异 + 6 组重复角色），A5/A10 混合。
   - `master_a10_4p_random`：100% A10、100% 4P 随机阵容。
   - `hard_lineup_mining_100pct`：
     - `--party-mode mixed`（默认）：混合 **2P**（15 组互异组合）、**3P**（20 组互异组合）与 **4P**（21 组阵容）全 A10 随机角色，按各人数段实时胜率自适应分配预算（2P 滞后时最高可升至 55%），并在组内按逆胜率与楼层亏空动态加权。
     - `--party-mode 2p`：在 2P A10 胜率尚低（`< 30%`）时自动先走 `ramp_a5_a10_2p`（40% A5 + 60% A10）过渡课程，待 2P 胜率稳定跨越 Boss 墙（盲测 `>= 35%` 或 A10 训练 `>= 30%`）后自动平滑晋级纯 A10，覆盖全部 21 组阵容（15 组互异 + 6 组镜像双人）。
2. **显存隔离盲测、认证与回归回滚**：
   - 每 `--eval-every-updates`（默认 `240`），或距上次评测超过 `--eval-interval-s`（默认 `14400s`）且至少推进 `--eval-min-updates`（默认 `120`）次更新时，拉起短生命周期子进程执行贪心 EMA 盲测，完成后立即释放显存。默认 `48` 局 / 4 环境；使用 `--eval-pause-trainer` 时为 `200` 局 / 64 环境（按可用内存自动下调环境数，标准误约 3pp）。执行时在保持固定面板 `(lineup, seed)` 集合完全不变的前提下采用 LPT 调度（先 4P → 再 3P → 最后 2P），配合每席位 `--eval-max-decisions`（默认 `4000`，对应 2P/3P/4P 上限 8k/12k/16k）与宽并发批处理（`max_wait_ms=6.0`、`min_group` 随并发缩放），消除队尾单局死循环与长尾空转。
   - Linux 下停止训练器时先发 `SIGINT` 并最多等待 120 秒，让其写完最终 checkpoint；超时才强制结束，且只结束本 run 的进程。
   - 盲测内容：
     - `mixed` 模式按 ~40% 2P / 25% 3P / 35% 4P 联合盲测，并在 `autopilot_eval.jsonl` 中额外记录 `by_party` 分人数段胜率与均层。
     - `2p` / `4p` 模式分别执行纯 2P / 纯 4P 随机阵容盲测。
   - 周期盲测固定复用同一套种子与阵容（评估面板），不同 checkpoint 在完全相同的对局上比较；传入 `--eval-stage1-games 200`（配合 `--eval-early-stop-z`，默认 `1.28`）可启用两阶段早停盲测，先测前 200 局切片，仅当单侧上置信界有希望超越当前最佳时才补测剩余 400 局并无损合并结果，减少无谓停机。面板标识（模式/局数）变化时，会先用新面板给现有 `best_coop_*.pt` 重测基线，再评估 `latest.pt`。每个 best 权重旁写入 `best_coop_*.eval.json` 记录其成绩。
   - 游戏种子是由评估域种子初始化的随机数发生器生成的 12 位字符串。它与训练种子来自不同的随机流，撞种概率可忽略，但训练端没有逐个排除面板种子。
   - 盲测胜率达到 `>= 83%` 时（仅当周期局数不足 30）升级至 30 局评估，达到 `>= 93%` 时自动升级为 50 局认证测试（使用面板外的新种子）；达成 50/50（100%）后写入 `GOAL_ACHIEVED.json` 并优雅停止训练。
   - 课程加权、健康快照与回归回滚只统计已完成（`result in ("win", "loss")`）的 `ep_source == "normal"` 对局（排除种子重放、中途分叉及重启导致的 `shutdown`/`lost` 中断局），覆盖全部 A10 合作对局（2P/3P/4P）。健康快照超过 240 次更新未刷新时放宽胜率要求，避免回滚点停留过旧。首次启用该口径时，旧快照另存为 `ckpt/healthy_best.pre_v2.pt`。
   - `--target-win-rate 0.5` / `--target-2p-win-rate 0.8`：固定面板整体胜率（或 `mixed` 模式下的 **2P 分项胜率**，且要求 3P/4P 不退化）达到目标后，再用面板外的新种子跑一次同样局数的确认评估；两次都达标才写入 `GOAL_ACHIEVED.json`、保存 `ckpt/achieved_target_<mode>_a10.pt` 并停止训练，否则继续训练。
   - 磁盘占用：训练器每 25 次更新写一个约 312MB 的 `ckpt/u<updates>.pt`，autopilot 按写入时间只保留最近 `--keep-milestones` 个（默认 `8`，`0` 为全部保留），`crash-u*.pt` 只保留最近 2 个；`latest.pt`、`healthy_best.pt`、`best_coop_*.pt` 不受影响。要长期保留某个快照请改名或复制到别处。在 WSL2 中，虚拟磁盘 `ext4.vhdx` 只增不减，删除文件后 Windows 盘空间不会归还，需 `wsl --shutdown` 后手动压缩。
   - WSL2 常驻训练：Windows 侧没有打开的 WSL 终端时，发行版默认空闲 15 秒后关机（仅通过 VS Code tunnel 连接或后台进程不算活动），训练随之中断。训练期间保持一个 WSL 终端窗口，或在 Windows 的 `.wslconfig` 中设置 `[general] instanceIdleTimeout=-1`。
3. **合作模型发布清单（`artifacts/coop_release.json`）**：
   - `mixed` / `4p` 模式：每次刷新最佳模型保存 `best_coop_4p_a10.pt`，导出 `best_COOP.snm` 至运行目录，并更新发布清单。
   - `2p` 模式：每次刷新最佳模型保存 `best_coop_2p_a10.pt`，导出 `best_COOP_2P.snm`，并更新发布清单。
   - 自动驾驶不写入 `dist/`。要在本地试玩新模型，运行 `python scripts/package_player_mod.py`。
   - 两种模式都还要求“打包选模”会选中这份新权重（例如胜过内置的通用权重），否则只留在运行目录；正式打包按下文“打包选模”规则重新导出。
   - `best_coop_*.pt` 会被下一次最佳覆盖。发版脚本先把要发布的权重、当时的配置与 `config_history.jsonl` 复制到 `artifacts/models/<槽位>-u<步数>-<sha256>/`，并从该副本打包（见 [RELEASE.md](./RELEASE.md)）。`artifacts/` 不受 Git 跟踪，请另做异地备份。

---

## 四、6 专精配对盲测、席位蒸馏与训练 A/B

### 1. 配对盲测（`eval_coop_vs_specialists.py`）

6 个单人 v2.2 专精模型按席位角色路由，与合作 checkpoint 在 autopilot 的同一套固定面板（评估域种子、相同阵容）上逐局配对，输出胜率、分角色胜率、分歧局数与符号检验 p 值：

```bash
PYTHONPATH=python .venv/bin/python -m sts2_rl.eval_coop_vs_specialists --party-mode 2p --games 200 --workers 48 \
    --coop-ckpt artifacts/runs/<run>/ckpt/latest.pt
```

- 路由策略是 `third_party/spirenet/py/spire/seat_specialists.py` 的 `SeatSpecialistPolicy`：每个网络只推理含自己角色的帧；席位内归一化后再跨席位比较，`UNDO_END_TURN` 只在没有其他动作时选择。
- 专精权重必须与训练线读取相同的 tokenizer 输入。v0.114.0 词表是 v0.115.0 的前缀（仅末尾追加），因此列入 `APPEND_ONLY_ANCESTORS` 白名单；其他不一致一律报错。
- 需要独占 GPU，请先停止或暂停训练。

### 2. 席位蒸馏（`ppo.seat_distil_*`，默认关闭）

- `ppo.seat_distil_dir`（6 个 `<ROLE>*.pt` 的目录）、`ppo.seat_distil_coef`（相对 `lr` 的步长）、`ppo.seat_distil_rows`（每步抽样行数，默认 `256`）、`ppo.seat_distil_every`（每几次更新做一步，默认 `4`；一步约耗时 7 秒）。策略预设可写 `seat_distil_coef` 开启。
- 在 PPO 更新之后做一个独立的辅助步：每行随机选一个有选择余地的席位，只让学生在**该席位内部**的动作分布靠近对应专精；席位之间的先后顺序没有梯度。不改 PPO 的 CUDA Graph，可在既有训练线上直接开启，也可与 `confident_keep` 同用。
- 单步 KL 超过 `seat_distil_max_kl`，或 PPO 的 `approx_kl` 超过 `target_kl` 一半时，自动缩小步长。`seat_distil_coef` 支持 `runtime_overrides.json` 热调（须以 `seat_distil_dir` 启动）；指标写入 learner 行的 `seat_distil`。
- **实测（2P A10，`coef=0.3`、每 4 次一步、训练 90 分钟）不建议开启**：固定面板 41/200，同批基线 63/200；采样胜率无显著差异（20.5% 对 21.6%），蒸馏 KL 仅从 1.51 降到 1.36。仅单次运行。

### 3. 训练 A/B 与吞吐对比（`train_ab.py`）

每个变体从同一 checkpoint 起跑，使用独立 run 目录，只改列出的键，不写入基准 run：

```bash
PYTHONPATH=python .venv/bin/python -m sts2_rl.train_ab --base-run artifacts/runs/<run> --tag ab1 \
    --duration-s 7200 --eval-games 200 --variant base --variant guided:ppo.shaping_end_scale=0.3
```

结果写入 `artifacts/runs/ab/<tag>.json`（吞吐、显存峰值、普通 A10 对局采样胜率及 95% 区间、可选盲测）。每个变体成功跑完、结果写入后会删除其 `ckpt/*.pt`（日志与 json 保留）；后续还要用这些权重时传 `--keep-checkpoints`。失败的变体保留 checkpoint 供排查。

---

## 五、实时训练作战大屏（`coop_monitor.py`）与 TensorBoard 桥接

`coop_monitor.py` 是一个零外部依赖的本地中文 Web 监控（Python 标准库 `http.server`，只读尾部读取运行日志，每 5 秒自动静默刷新），同时兼容 **2P / 3P / 4P 与混合人数**训练：

- **顶部控制台**：自动发现 `artifacts/runs/` 下全部合作运行并按运行状态与更新时间排序，一键切换不同 2P / 4P / 混合运行；支持按人数（`全部` / `2P` / `3P` / `4P`）与近窗局数（400 / 1200 / 3000 局）实时筛选。
- **核心视图**：目标胜率进度条（叠加 6 专精基线）、冷编译/全速训练/盲测状态灯与下次盲测倒计时、红绿灯健康体检（GPU 显存/功耗/WDDM 换页检测、CUDA 图池废弃数、Swap/可用内存、2P 阵容均衡宏平均胜率、配置漂移提示、吞吐、有效反传、Host P99、策略 KL、陈旧度、RLOO 命中率）、各人数局数与实际决策步数占比卡片、盲测 95% 置信区间折线图、近窗采样胜率与均层走势、2P 6×6 双人热力图、全人数通用 6 角色综合胜率柱状图与最强/最弱阵容 Top 10 榜、8 阶爬塔生存漏斗、头号杀手 Boss 榜与最近 25 局实时战报滚动流。

```bash
# 启动实时中文 Web 作战大屏（默认监听 127.0.0.1:8765，可选 --run-name / --run-root / --host / --port）
PYTHONPATH=python .venv/bin/python -m sts2_rl.coop_monitor --port 8765
# 浏览器打开 http://127.0.0.1:8765/

# 持续监听并增量写入 <run_dir>/tb
python -m sts2_rl.spirenet_tb_bridge --run-dir ../artifacts/runs/spirenet_coop_a10_all6

# 清理旧事件文件并从 JSONL 日志干净重建
python -m sts2_rl.spirenet_tb_bridge --run-dir ../artifacts/runs/spirenet_coop_a10_all6 --rebuild --once
```

---

## 六、玩家端协同、模型路由与容错护栏

- **按人数合作模型路由（`CharacterModelResolver.ResolveCoopSnm`）**：联机时按 `playerCount` 依次查找 `models/COOP_{2P,3P}_<CHAR>.snm` / `models/<CHAR>_COOP_{2P,3P}.snm` → `models/COOP_{2P,3P}.snm` → `models/COOP_<CHAR>.snm` → `models/COOP.snm` → 单人专精 `models/<CHAR>.snm`（例如 2P 优先使用 `COOP_2P.snm`，3P/4P 使用 `COOP.snm`）。
- **打包选模（`python/sts2_rl/coop_gate.py` → `artifacts/coop_release.json`）**：`coop_gate` 按各权重自身的盲测记录选取每个槽位最好的 `best_coop_*.pt`（按胜率的 95% Wilson 置信下界排序，避免小样本偶然高分胜出；2P 同时比较 v2.2 与旧版 run），连同固定的 SpireNet-Universal 一起比较；没有盲测记录的权重不入选。仅当 `COOP.snm` 实测 2P 胜率不低于 2P 专用模型时跳过 `COOP_2P.snm`。结果写入发布清单（权重路径、SHA-256、盲测记录）；自动驾驶每次刷新最佳模型时更新清单，手动续训后运行 `python -m sts2_rl.coop_gate`。
  `scripts/package_player_mod.py` 与 `scripts/check_spirenet_and_release.py` 只读清单，不扫描训练目录：没有清单时使用固定的 Universal 权重并打印警告；清单中的权重已改动、或固定版本已更换时报错。可用 `--coop-manifest` 指定其他清单，`--coop-checkpoint` / `--coop-2p-checkpoint` 直接覆盖。
- **内置通用合作权重（[SpireNet-Universal](https://github.com/plebrother/spirenet-universal)，MIT）**：`schemas/spirenet/universal_release.json` 固定来源、SHA-256 与盲测记录，权重取自子模块 `third_party/spirenet-universal/weights/`（`git submodule update --init third_party/spirenet-universal`），作为 `COOP` 槽候选参与上述排序；缺失或哈希不符时打包报错。它按 v0.114.0 词表训练（与 Mod 随包词表一致）。其原有胜率头与层数头在多人帧上失准，清单中的 `outcome_head`（`schemas/spirenet/universal_outcome_head.pt`，见第七节）在导出时替换这一个小输出头；没有它时导出写入 `multiseat_outcome_heads=false`。联机时 Mod 显示胜率、剩余层数和本地座位各选项的胜率变化。
  - 2026-12-25 原版通用权重在本项目评估种子上、v0.115.0 宿主、PyTorch fp32：2P 161/272（59.2%）、3P 41/45、4P 60/63；同批 2P 配对 200 局胜 120 局，原 2P 合作模型胜 58 局。141 个真实多人帧上，纯 .NET 的 fp32 与 int8 首选动作均与 PyTorch 一致。
  - 2026-12-27 基于该权重继续微调的 `spirenet_coop_universal_a10_all6`（`u701`，`v0.3.1` 随包）400 局 A10 盲测总胜率 **82.0%**（328/400）：**2P** 60.6%（97/160；不含愚者 67.9% [74/109]，含愚者 45.1% [23/51]）、**3P** 91.0%（91/100；不含愚者 96.0% [48/50]，含愚者 86.0% [43/50]）、**4P** 100.0%（140/140；不含愚者 100.0% [47/47]，含愚者 100.0% [93/93]）。
  - 2026-12-28 同一运行续训到 `u2168`（`v0.3.4-rc.1` 随包）400 局盲测总胜率 **84.5%**（338/400）：**2P** 65.6%（105/160；不含愚者 71.6% [78/109]，含愚者 52.9% [27/51]）、**3P** 93.0%（93/100；不含愚者 96.0% [48/50]，含愚者 90.0% [45/50]）、**4P** 100.0%（140/140）。
- **联机公平观测与悬浮角标修复（`Sts2Rl.SpireObs`）**：
  - `RunContext.SeatScreen` / `SeatStatusBits` 通过公开 UI 可见同步器（`PeerInputSynchronizer`、`CombatManager`、`MapSelectionSynchronizer`、`EventSynchronizer`、`TreasureRoomRelicSynchronizer`、`RestSiteChoices`）补全多人各席位状态，消除原单人桩抛出的异常。
  - `RoomDecisions` 填充多人地图、共享事件与宝箱遗物的 `SeatVotes`（并在联机宝箱房跳过 `Skip` 动作）。
  - `SpireUiAnchors.Collect(..., localSeat)` 过滤为仅渲染本地席位动作的悬浮概率角标，确保联机同时保留队友动作用于 Co-op Yield 判断时界面角标依然准确。
- **Co-op Yield（`CoopYieldGuard.cs`）**：默认触发阈值为队友动作概率 `>= 0.20`（结束回合让先 `>= 0.25`）、领先比例 `>= 1.15`（或队友正在战斗中选牌），超时上限 `10000ms`（避免 AFK 或分歧队友导致死锁，支持 `F7` 跳过）。
- **Save & Load 韧性（`SaveLoadGuard.cs`）**：整局重载默认宽限期 `1200ms`，战斗重载默认宽限期 `800ms`，防止半同步帧期间误操作。
- **发布策略**：Steam Workshop 可见性由 `scripts/release.py` 按版本号决定（正式版 `public`，预发布版 `friends_only`），打包产物随包分发 6 个 SpireNet 专精 `.snm` 权重与按上述规则选出的合作模型。上游 SpireNet 新版本由 GitHub Actions（`.github/workflows/upstream-check.yml`，对照 `schemas/spirenet/upstream_release.json`）每周检查；多人模型在本机运行 `scripts/check_spirenet_and_release.py` 发布，选中的合作权重有变化且达到 `--min-coop-4p-wr`（默认 `0.50`）或 `--min-coop-2p-wr`（默认 `0.45`）时才打包发布。

---

## 七、重训联机胜率 / 剩余层数输出头（`coop_outcome_heads.py`）

SpireNet-Universal 原有的胜率头和层数头在多人帧上不可用。本工具冻结整个网络，只重训 `aux_head`，动作与价值输出不变；`fit` 写出的 `outcome_head.pt` 提交为 `schemas/spirenet/universal_outcome_head.pt` 并在清单中固定 SHA-256。

```bash
export PYTHONPATH=python
H=".venv/bin/python -m sts2_rl.coop_outcome_heads"   # 默认输出到 artifacts/outcome_heads/
$H collect --split train --games-per-party 2000      # 训练种子域；分片保存，中断后重跑即续采
$H collect --split eval --games-per-party 500         # 评估种子域，只用于报告
$H fit                                               # 写出 *-outcome.pt 与 report.json

.venv/bin/python -m sts2_rl.coop_outcome_monitor     # 进度与结果监控 http://127.0.0.1:8766
```

- 对局为 2P / 3P / 4P 各三分之一，A10 / A5 / A0 为 70% / 15% / 15%，贪心出牌；旧版词表的检查点会先迁移到模拟器词表。
- 劣势局（`collect --disrupt`，写入 `train_low` / `eval_low`，`--extra-batch` 取未用过的编号）：4 人 A10 自然对局几乎不输，低胜率局面很少。在随机的一段楼层里，非战斗选择掺随机动作（牌组变弱），战斗中掺随机动作直到全队血量降到随机目标值；该段结束后恢复正常打法，只标注之后的局面，因此标签仍是“从此由模型打完”的胜负。验收：`eval_low` 中预测低于 60% 的三档各 ≥100 局、与实际相差 ≤10 个百分点，且正常评估集仍达标。
- 训练集约 1,200 局后验证指标基本不再提升（固定测试局上的学习曲线，2026-12-26），不必采满默认的每种人数 2,000 局；评估集需要更大，每种人数 200 局时 2P 胜率本身就有约 ±6 个百分点的抽样误差。
- 监控按进度日志显示状态，需把各步输出追加到 `artifacts/outcome_heads/pipeline.log`，全部结束时写一行 `HEADS_PIPELINE_EXIT=<退出码>`。
- 达标线（评估集，每种人数）：平均预测与实际相差 ≤5 个百分点；局数 ≥30 的分档相差 ≤10 个百分点；Brier 低于恒定猜测；AUC ≥0.70。
- 当前随包的输出头（2026-12-26）：训练集为自然对局 2P / 3P / 4P 874 / 863 / 5,796 局（4P 含追加的 5,000 局 A10），外加 3,000 局 4P 劣势局。正常评估集（500 / 499 / 1,487 局）三种人数全部达标：实际胜率 77.5% / 94.1% / 98.4%，平均预测 77.4% / 93.4% / 98.5%。4P 劣势评估集（642 局有样本）低于 60% 的三档：预测 8% / 30% / 51%，实际 5% / 29% / 50%（各 124～160 局）。int8 主干与 fp32 的胜率平均相差 ≤0.07 个百分点（最大 0.45）。
- 选项胜率变化（2026-12-26，模拟器方向检查，随包 `COOP.snm`；单人列为同一取样下的专精模型对照）。这只检查方向，不验证数值大小；升级方向未达到单人水平，但没有超过 1 个百分点的反向值。

  | 检查 | 单人 | 2P | 3P | 4P |
  |---|---|---|---|---|
  | 加一张诅咒，胜率下降 | 99.7% | 99.7% | 100% | 100% |
  | 删一张打击，胜率不下降 | 99.4% | 100% | 98.6% | 96.1% |
  | 升级一张牌，胜率不下降 | 99.4% | 88% | 84% | 83% |
  | 升级反向超过 0.3 个百分点 | 0.3% | 1.4% | 0.3% | 0% |
  | 选牌首选比最高预测选项低 ≥1 个百分点 | 1.5% | 8.8% | 1.7% | 0% |
