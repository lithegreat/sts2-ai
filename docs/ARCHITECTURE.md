# 架构与目录总览

本文档面向开发者与贡献者，说明 `sts2-rl` 的仓库结构、核心不变量、纯 .NET 9 玩家端推理架构及日常验证命令。

---

## 一、整体路线

本项目采用**单人直接使用 SpireNet v2.2 全 6 角色专精模型 + 基于 SpireNet 训练多人合作（2P / 3P / 4P）模型 + 零外部依赖纯 .NET 9 玩家端 Mod**的架构：

```text
单人游玩（开箱即用）
  SpireNet v2.2 6 角色权重 (.pt) ──► export_spirenet.py ──► models/<CHARACTER>.snm
                                                                │
多人合作（微调 + 盲测选模）                                       ▼
  SpireNet 19M ──► spirenet_coop_finetune / autopilot ──► coop_release.json ──► 打包脚本 ──► models/COOP[_2P].snm ──► Sts2AiAutoPlay (.NET 9 SIMD)
```

---

## 二、仓库目录结构

```text
.
├── src/
│   ├── Sts2Rl.PlayerMod/      # 玩家端 Mod（Sts2AiAutoPlay：可拖动 10 语言 HUD、热键、调度器、Workshop 文案）
│   └── Sts2Rl.WorkshopI18n/   # Steamworks ISteamUGC 10 国语言创意工坊文案同步工具
├── third_party/
│   ├── sts2-ai-core/          # 共享核心子模块（lithegreat/sts2-ai-core）：
│   │   ├── src/Sts2Rl.Inference/  # 纯 .NET 9 SIMD SpireNet (.snm) 推理引擎与玩家端护栏
│   │   ├── src/Sts2Rl.SpireObs/   # MIT 许可 SpireHost.Obs 公平观测编码、UI 主题与实时扫描/执行适配层
│   │   ├── src/Sts2Rl.PeAudit/    # 打包时运行的 Steam Workshop 规则 1–5 PE 元数据自检
│   │   ├── schemas/spirenet/      # SpireNet 词表、公平本地化表与 spire-advisor 同步基线
│   │   └── third_party/spire-advisor/ # 上游 spire-advisor 子模块
│   ├── spirenet/              # MIT 许可 SpireHost 无头宿主与 spire.train 异步 PPO 栈
│   └── spirenet-universal/    # MIT 许可 SpireNet-Universal 多人基础权重子模块
├── configs/
│   └── coop/                  # 三层声明式多人训练配置（hardware / rewards / policy / hosts）
├── python/
│   ├── sts2_rl/               # 训练端：多人微调/自动驾驶、实时 Web 作战大屏、6 专精配对盲测、训练 A/B、TB 桥接、选模与种子隔离
│   ├── sts2_export/           # 模组端工具：.snm 导出、C# 代码生成与合作模型发布清单（不依赖 sts2_rl）
│   └── tests/                 # Python 单元测试（种子隔离、配置校验、PyTorch ↔ 纯 .NET 9 数值对齐 parity 测试）
├── tests/
│   └── Sts2Rl.Tests/          # C# 单元测试与 --infer-snm 跨端对齐执行器
├── schemas/
│   ├── seed_domains_v1.json   # 训练 / 评估种子域物理隔离契约
│   └── spirenet/              # 上游 SpireNet 与 SpireNet-Universal 版本追踪清单
├── scripts/
│   ├── package_player_mod.py  # 编译 Mod、导出单人/多人 .snm、生成安装包与 Workshop 工作区并做 PE 自检
│   ├── release.py             # SemVer 发版、同步工坊 changeNote、打 v* tag、推送与上传
│   ├── check_spirenet_and_release.py # 上游 SpireNet 检查（GitHub Actions 每日运行）与多人模型包发布
│   ├── sync_spire_advisor.py  # 校验/同步 third_party/sts2-ai-core 内的 spire-advisor 上游基线
│   ├── check_teammate_compat.py # 校验 Sts2AiAutoPlay 与 Sts2AiTeammate 跨 Mod ABI / 清单 / 双仓联合编译兼容
│   ├── sync_docs_site.py      # 从 CHANGELOG.md 同步玩家说明书更新日志
│   ├── sync_workshop_i18n.py  # 同步 10 国语言创意工坊标题与描述
│   └── release_common.py      # 跨平台公共辅助（Windows / WSL2）
├── .github/workflows/
│   ├── ci.yml                 # push / PR 自动化测试与清单校验
│   ├── pages.yml              # 正式版发布触发 MkDocs 玩家说明书部署
│   ├── release.yml            # v* tag 触发自动校验版本、测试并发布双语 GitHub Release
│   └── upstream-check.yml     # 每日检查 SpireNet 与 spire-advisor 上游新版本
└── docs/                      # 分类文档目录（详见 docs/README.md）
```

---

## 三、核心系统不变量

1. **严格 POMDP（公平观测）**
   - `Sts2Rl.SpireObs` 仅读取玩家 UI 可见的白名单字段（手牌、血量、敌人意图、公开牌堆多重集、地图以及联机队友可见状态与投票）；严禁读取随机数种子、抽牌顺序、未揭示事件或未来掉落。
2. **PyTorch 与纯 .NET 9（`.snm`）数值对齐**
   - `python/sts2_export/export_spirenet.py` 导出的 int8 / FP16 `.snm` 文件由 `third_party/sts2-ai-core/src/Sts2Rl.Inference/SpireNet/` 加载执行（Transformer Block 逐行 int8 权重直接常驻内存并在 SIMD 寄存器内即时解包 W8A32），涵盖全 6 角色 v2.2 与多人 `coop_control_v1/v2` 控制模块，通过 `python/tests/test_spirenet_parity.py` 验证跨端数值一致。
3. **训练 / 评估种子域物理隔离**
   - 训练种子 `[0, 0x7FFFFFFF]` 与评估种子 `[0x80000000, 0xFFFFFFFF]` 按最高位互斥（见 `schemas/seed_domains_v1.json` 与 `python/sts2_rl/seeds.py`）。
4. **玩家端纯托管安全边界**
   - 玩家端仅分发 3 个纯托管 .NET 9 DLL（`Sts2AiAutoPlay.dll`、`Sts2Rl.Inference.dll`、`Sts2Rl.SpireObs.dll`），零原生 DLL / P/Invoke / `System.IO` / `System.Net` / 外部进程调用，所有偏好存储均通过游戏官方 `ModStorage` 完成，并通过 `Sts2Rl.PeAudit` 规则 1–5 校验。
   - 内置 `SpireNetPredictionCache`（画面未变时复用结果并限制最多 4 推理线程）、`SpireNetCycleGuard`（拦截非战斗死循环）、`CoopYieldGuard`（联机高优先级队友动作让先）、`SaveLoadGuard`（单人/多人读档与重同步宽限期）与 `CharacterModelResolver`（单人选专精，联机按人数路由 `COOP_2P.snm` → `COOP.snm` → 专精）。
5. **跨 Mod 共装与三仓对称兼容守卫（`Sts2AiAutoPlay` × `Sts2AiTeammate`）**
   - 所有跨 Mod 常量、ABI 版本与共享内存状态统一收口于 `third_party/sts2-ai-core`：`SharedModContract`（ModId / HarmonyId / 词表与本地化路径）、`CoreApiVersion`（语义化主/次 ABI 版本）、`SharedSnmModelCache`（跨 Mod 共享只读 `COOP.snm` 实例与惰性 `.snm` 文件头探测）、`RunContext`（按 `RunState` 共享公开抽牌堆追踪）、幂等 `SpireObsBridge` 与异常隔离的 `HudExtensionRegistry`。
   - 改动 `sts2-ai`、`sts2-ai-teammate` 或 `sts2-ai-core` 任意一仓时，均由 `check_cross_mod_compat.py`（本仓薄封装 `scripts/check_teammate_compat.py`）与三仓对称 CI 校验清单、静态 API 表面与下游测试；完整规范见 [CROSS_MOD_COMPAT.md](../third_party/sts2-ai-core/docs/CROSS_MOD_COMPAT.md)。

---

## 四、开发环境与核心验证命令

环境要求：
- **OS**：Windows 11 或 WSL2
- **.NET SDK**：`9.0.321`（`global.json` 锁定）
- **Python**：`3.12`（`.venv`，仅训练与导出模型需要）
- **GPU**：支持 CUDA 的 NVIDIA 显卡（仅多人训练需要）

安装 Python 依赖（版本由 `uv.lock` 固定，详见 [GUIDE.md](./GUIDE.md)）：

```bash
uv sync
```

日常验证命令（激活 `.venv` 后）：

```bash
# 1. Python 单元测试（种子隔离 + 配置/脚本校验 + PyTorch ↔ .NET 9 数值对齐）
cd python && python -m pytest -q && cd ..

# 2. C# 单元测试（核心 ABI 契约测试 + 推理与护栏测试）
dotnet run --project third_party/sts2-ai-core/tests/Sts2Rl.Core.Tests/Sts2Rl.Core.Tests.csproj --configuration Release
dotnet run --project tests/Sts2Rl.Tests/Sts2Rl.Tests.csproj --configuration Release

# 3. 跨 Mod 兼容性校验（同级有 sts2-ai-teammate 时可加 --strict-submodule --build 联合编译并跑双份 PE 审计）
python scripts/check_teammate_compat.py

# 4. 玩家端 Mod 编译、模型导出与 Workshop PE 自检
python scripts/package_player_mod.py
```

---

## 五、相关文档

- 返回总索引：[docs/README.md](./README.md)
- 多人训练与调优细节：[docs/SPIRENET_COOP.md](./SPIRENET_COOP.md)
- 打包与发布全流程：[docs/RELEASE.md](./RELEASE.md)
