# AGENTS.md

本文件面向在本仓库工作的 AI 编程代理，采用**渐进式披露（Progressive Disclosure）**组织：
- **第 0 层（常驻必读）**：不可违背的系统不变量与核心验证命令。
- **第 1 层（按任务路由）**：根据当前任务定位需要深入的模块，避免无关上下文加载。
- **第 2 层（按需深读）**：仅在修改对应子系统前，按指引阅读 Schema、契约文档与专项测试。

---

## 第 0 层：核心不变量（Always-On）

本项目采用**单人直接使用 SpireNet 专精模型 + 基于 SpireNet 训练多人合作（Co-op）模式 + 零外部依赖纯 .NET 9 玩家端 Mod**的路线，不再保留从零本地训练或旧 `.s2m` 管线。在任何改动中都必须满足以下硬约束：

1. **严格 POMDP（零隐藏状态泄漏）**
   - 观测只允许包含玩家 UI 可见的白名单字段（经 `Sts2Rl.SpireObs` 与 `third_party/spirenet` 公平编码）；严禁读取或泄露 `Rng`、种子、抽牌堆顺序、未揭示事件、未来掉落、怪物内部状态或对象哈希/GUID。
2. **PyTorch / 纯 .NET 9（`.snm`）数值强一致**
   - 凡涉及 SpireNet 架构升级（如 `v2.2` 专精控制模块）、帧编码、特征表或 `.snm` 权重格式的修改，必须同时保持 `python/sts2_export/export_spirenet.py` 与共享核心子模块 `third_party/sts2-ai-core/`（`src/Sts2Rl.Inference/SpireNet/` 与 `src/Sts2Rl.SpireObs/`）一致，并通过 `test_spirenet_parity.py` 跨端对齐测试。
   - 训练与模组的依赖方向固定：`python/sts2_rl`（训练）可引用 `python/sts2_export`（导出与发布清单）；`sts2_export` 与 `scripts/` 不得引用 `sts2_rl`，训练也不得写入 `dist/`。合作模型只经 `artifacts/coop_release.json` 交给打包脚本；发版时归档到 `artifacts/models/` 再打包。
   - Python 依赖声明在 `python/pyproject.toml` 并由根目录 `uv.lock` 固定；改依赖后运行 `uv lock`。
3. **种子域物理隔离**
   - 训练种子 `[0, 0x7FFFFFFF]` 与评估种子 `[0x80000000, 0xFFFFFFFF]` 严格互斥（见 `schemas/seed_domains_v1.json` 与 `python/sts2_rl/seeds.py`）；评估集不得进入训练采样。
4. **运行环境与安全边界**
   - 支持 Windows 11 原生与 WSL2；`scripts/` 下的打包发布脚本是跨平台 Python，不要新增 PowerShell 脚本；.NET SDK 锁定为 `global.json` 中的 `9.0.321`。
   - 仓库内不得硬编码机器路径（盘符、用户主目录、WSL 挂载点等）：代码相对仓库根目录或运行时探测，文档用相对路径；由 `python/tests/test_release_scripts.py` 检查。
   - 定时任务只用 GitHub Actions（`.github/workflows/`）；不要在本机创建计划任务、cron 或常驻服务。多人模型发布依赖本地权重，手动运行脚本。
   - 玩家端 Mod 必须保持纯托管 .NET 9（零原生 DLL / P/Invoke / `System.IO` / `System.Net` / 进程调用，全部读写经 `ModStorage`），并保证 `package_player_mod.py` 的 Steam Workshop 规则 1–5 PE 自检（`src/Sts2Rl.PeAudit`）通过。
   - 严禁向游戏原始安装目录或用户个人 Steam 存档写入任何测试/训练文件。
5. **共享核心库与上游最小化复用（`third_party/sts2-ai-core` + `spire-advisor`）**
   - `Sts2Rl.Inference`、`Sts2Rl.SpireObs`、`Sts2Rl.PeAudit`、`schemas/spirenet/{vocab.json,fair-localization-eng.json,spire_advisor_sync.json}`、`site/shared/`（通用玩家说明书页面 + `scripts/mkdocs_shared_docs.py` hook）与 `third_party/spire-advisor` 统一由独立共享核心仓库 `third_party/sts2-ai-core`（`lithegreat/sts2-ai-core`）维护，供 `sts2-ai` 与 `sts2-ai-teammate` 共同复用；公共 ABI 须保持向后兼容（由 `CoreApiVersion`、`SharedSnmModelCache`、`RunContext` 同局共享 `DrawKnowledge`、`Sts2Rl.Core.Tests` 反射契约测试与 `python scripts/check_teammate_compat.py [--build]` 守卫）。
   - 复用上游 `spire-advisor` 代码严格遵循优先级：**`.csproj` 直接链接编译 > 代码生成（如 `codegen_ux_guard.py`） > 编译期精确锚点补丁（`UpstreamPatch.targets` + `upstream_patches.xml`，新增辅助逻辑放 `Support/` 或 `partial class`） > 本地完整覆写**；严禁为微小改动整份拷贝上游文件。
   - 上游 `HostSrc/` 全部 `.cs` 文件须 100% 纳入受控清单（直链 / 补丁 / `ignored_hostsrc_files`）；仅允许真正深度分叉的覆写保留本地文件，并与其对应上游文件及 `server/ux_guard.py` 一起在 `third_party/sts2-ai-core/schemas/spirenet/spire_advisor_sync.json` 记录 SHA-256 基线，改动后通过 `python scripts/sync_spire_advisor.py --check` 与 `test_ux_guard_sync.py` 校验 0 漂移。
6. **文档与代码同步**
   - 凡新增模块、改动架构/协议/导出格式、增删 CLI 参数或变更用户可见行为，必须在同一任务中及时更新 `README.md`、`README.zh-CN.md`、`docs/` 下对应分类文档（索引见 `docs/README.md`）与 `AGENTS.md`（保持 `AGENTS.md` 渐进式披露的精简结构）。
   - **玩家说明书网页（`site/docs/`，MkDocs Material + GitHub Pages）**是面向普通玩家使用教程的**唯一数据源**（`docs/GUIDE.md` 只保留开发/训练快速入口并链向 `site/docs/`）。变更玩家可见功能或内置模型胜率时，须同步更新 `site/docs/` 下的中英文页面；线上网页只随正式版发布部署（推送 `main` 和预发布版不会更新，见 `docs/RELEASE.md`）；`site/docs/changelog*.md` 由 `python scripts/sync_docs_site.py` 从根目录 `CHANGELOG.md` 的“面向玩家”小节自动生成，CI 与发版前用 `python scripts/sync_docs_site.py --check` 和 `mkdocs build --strict` 校验零漂移。
   - 创意工坊描述（`src/Sts2Rl.PlayerMod/workshop/description.txt` 与 `src/Sts2Rl.PlayerMod/workshop/i18n/` 下全部语言文件）分两处维护（默认的 `description.txt` 只用英文，内容与 `description.english.txt` 一致），改动须同步到全部语言，并在需要时通过 `scripts/sync_workshop_i18n.py` 校验/同步：
     - “主要功能”与胜率：只在有重要功能改变或内置模型胜率改变时于同一任务中更新；小型提示、修复（含性能、稳定性修复）不写入。
     - “最近更新”小节（开源致谢之前，前后用 `[hr][/hr]` 分隔）：每次更新时写入更新说明（含修复），只保留最近两个版本，取自 `CHANGELOG.md` 的面向玩家部分。
     - 改动说明（ChangeNote）：`release.py` 与 `sync_workshop_i18n.py` 上传时自动在首行加 `v版本号`，源文件里不要手写；每次发版更新 `workshop/i18n/metadata.json` 中各语言的 `changeNote`。
7. **原子化 Git 提交**
   - 每次提交只包含一个逻辑完整、可独立回滚的变更；提交前确认 `git status` 与 `git diff` 干净准确。

### 核心验证命令

```bash
# Python 测试（先激活 .venv；Windows 下建议设置 PYTHONUTF8=1）
cd python && python -m pytest -q && cd ..

# C# 单元测试（仓库根目录）
dotnet run --project tests/Sts2Rl.Tests/Sts2Rl.Tests.csproj --configuration Release

# 玩家端 Mod 编译与打包自检（仓库根目录）
python scripts/package_player_mod.py
```

---

## 第 1 层：按任务路由（Task Routing）

仅根据你的当前任务阅读对应行所列的入口文件，无需通读全仓：

| 任务领域 | 关注目录 / 核心入口 | 修改前必读（第 2 层） | 最小验证范围 |
|---|---|---|---|
| **SpireNet 多人合作训练 / 评估 / 监控** | `configs/coop/`（WSL RTX 5070 `full_2p_wsl` 需要 28GB WSL 内存上限，76 环境 Linux `epoll`；低内存宿主见 `configs/coop/hosts/`）、`python/sts2_rl/coop_config.py`、`coop_gate.py`（选模并写发布清单）、`coop_monitor.py`（2P/3P/4P 实时中文 Web 作战大屏）、`runtime_overrides.py`、`spirenet_coop_finetune.py`、`spirenet_coop_autopilot.py`、`eval_coop_vs_specialists.py`、`train_ab.py`（训练 A/B 与吞吐对比）、`spirenet_tb_bridge.py`、`steam_presence.py`、`coop_outcome_heads.py` / `coop_outcome_monitor.py`（重训联机胜率/层数输出头及其监控）、`seeds.py`、`third_party/spirenet/` | `docs/SPIRENET_COOP.md`、`schemas/seed_domains_v1.json` | `pytest tests/test_seeds.py tests/test_coop_config.py tests/test_runtime_overrides.py tests/test_spirenet_coop.py` + `--prepare-only` 冒烟 |
| **纯 .NET 9 SpireNet 推理引擎 / `.snm` 导出** | `third_party/sts2-ai-core/src/Sts2Rl.Inference/`（`SpireNet/`、`TensorOps.cs`、`CharacterModelResolver.cs`、`CoopYieldGuard.cs`、`ActionQueueActivityClassifier.cs`、`SaveLoadGuard.cs`、`ActionStabilityGuard.cs`、`PlayerUxGuard.cs`、`PotionDiscardGuard.cs`、`UxGuardTables.g.cs`、`HudPreferences.cs`）、`python/sts2_export/`（`export_spirenet.py`、`codegen_snm_loader.py`、`codegen_ux_guard.py`、`model_release.py`）、`schemas/spirenet/upstream_release.json`、`schemas/spirenet/universal_release.json`（内置合作权重固定版本，权重在子模块 `third_party/spirenet-universal/`） | `python/tests/test_spirenet_parity.py`、`schemas/spirenet/upstream_release.json` | `dotnet run --project tests\Sts2Rl.Tests\Sts2Rl.Tests.csproj -c Release` + `pytest tests/test_spirenet_parity.py tests/test_ux_guard_sync.py` |
| **玩家端 Mod（HUD / 观测 / 打包 / 工坊发布 / 玩家文档站）** | `src/Sts2Rl.PlayerMod/`（`PlayerAiMod*.cs`、`AiModOverlay.cs`、`HudLocalization.cs`、`i18n/<语言代码>.json`（文案类型定义在 `third_party/sts2-ai-core/src/Sts2Rl.Inference/HudStrings.cs`）、`workshop/`）、`site/docs/` + `mkdocs.yml`（玩家说明书 GitHub Pages 唯一数据源）、`third_party/sts2-ai-core/src/Sts2Rl.SpireObs/`（28 个未改动上游文件直接由 `.csproj` 链接自 `third_party/sts2-ai-core/third_party/spire-advisor/mod/`；12 个微小改动文件经 `UpstreamPatch.targets` + `upstream_patches.xml` 在编译期注入；本地仅保留 5 个深度联机/多语言/内存加载覆写与 `Support/`、`Advisor/DeckWhatIf.cs`、`UI/HudTheme.cs`）、`third_party/sts2-ai-core/schemas/spirenet/spire_advisor_sync.json`、`src/Sts2Rl.WorkshopI18n/`、`third_party/sts2-ai-core/src/Sts2Rl.PeAudit/`、`scripts/`（`package_player_mod.py`、`release.py`、`launch_local_coop.py`、`sync_spire_advisor.py`、`check_teammate_compat.py`、`sync_docs_site.py`、`check_spirenet_and_release.py`、`sync_workshop_i18n.py`、`release_common.py`）、`.github/workflows/`、`CHANGELOG.md` | `scripts/package_player_mod.py`（产物清单、PE 规则 1–5 自检与安装布局）、`third_party/sts2-ai-core/schemas/spirenet/spire_advisor_sync.json` | `python scripts/sync_spire_advisor.py --check` + `python scripts/check_teammate_compat.py` + `python scripts/sync_docs_site.py --check` + `mkdocs build --strict` + `python scripts/package_player_mod.py` + `pytest tests/test_release_scripts.py tests/test_docs_sync.py tests/test_ux_guard_sync.py` |

---

## 第 2 层：按需深读指引（On-Demand Deep Context）

只有在触及以下边界时，才加载对应深层文档：

- **查 `sts2.dll` API 与宿主约束**：直接核对本地程序集元数据或反编译源码，未核实的 API 不要凭空假设。
- **升级上游 SpireNet 模型（如 `v2.2`）**：先核对 `schemas/spirenet/upstream_release.json` 与上游 `YuuLuo/spirenet` / `YuuLuo/spire-advisor` 改动，同步补齐 `export_spirenet.py` 与 `third_party/sts2-ai-core/src/Sts2Rl.Inference/SpireNet/` 算子，并以 `test_spirenet_parity.py` 验证位级/浮点对齐后再替换内置权重。
- **同步 `third_party/sts2-ai-core/third_party/spire-advisor` 上游更新**：依次运行 `python scripts/sync_spire_advisor.py --update [--ref <tag>]` → `--diff` 审查并合并受影响的本地覆写 / `ux_guard.py` 逻辑 → 补齐新增 `HostSrc` 文件或修复失效补丁锚点 → `--ack` 更新 `third_party/sts2-ai-core/schemas/spirenet/spire_advisor_sync.json` 基线 → 运行 `pytest tests/test_ux_guard_sync.py` 与 `python scripts/package_player_mod.py` 验证编译与 PE 合规。
- **新增或修改测试**：优先在现有测试文件中补充最小聚焦用例；不要生成临时规划 Markdown 文件，并在任务结束前清理临时产物。
