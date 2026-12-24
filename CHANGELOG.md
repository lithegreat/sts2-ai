# Changelog

本项目采用 [Semantic Versioning](https://semver.org/) 管理 Mod 版本：
- Mod 代码与功能发版使用 `vX.Y.Z` tag（与 [Sts2AiAutoPlay.json](src/Sts2Rl.PlayerMod/Sts2AiAutoPlay.json) 的 `version` 严格一致），推送 tag 后自动触发 [release.yml](.github/workflows/release.yml)。
- 多人模型包由 [check_spirenet_and_release.py](scripts/check_spirenet_and_release.py) 在本机手动发布，使用 `coop-models-YYYYMMDD-HHmm` tag；上游 SpireNet 版本检查由 [upstream-check.yml](.github/workflows/upstream-check.yml) 每周运行。

每个版本建议包含：
- **面向玩家（Steam 创意工坊公开评论 / ChangeNote）**：通俗易懂的中英双语更新摘要，可直接复制粘贴到创意工坊评论区。
- **开发者变更**：技术改动与验证说明。

## [Unreleased]

### 开发者变更
- 项目以 `GPL-3.0-or-later` 授权（新增 [LICENSE](LICENSE)，随 Mod 安装包与创意工坊内容分发）；SpireNet / spire-advisor 部分仍为 MIT。
- 打包与发布脚本由 PowerShell 改为跨平台 Python（`scripts/*.py`，参数改为 `--kebab-case`），PE 合规检查移入 `src/Sts2Rl.PeAudit`。
- 移除仓库内的硬编码机器路径（并加测试防止回归）；安装脚本改为向 Steam 注册表与 `libraryfolders.vdf` 查询游戏位置，任意盘符的 Steam 库都能识别。
- 上游 SpireNet 检查改由 GitHub Actions 每周运行，移除本机计划任务注册。
- 修复安装脚本两处转义错误（标题中的 `&`、末行的 `<CHARACTER>`），安装文件固定使用 CRLF 换行。

## [0.1.3] - 2026-12-24

### 面向玩家（Steam 创意工坊评论区 / ChangeNote）

**中文**
- 更新 2P 联机模型：同一组 600 局 A10 评估中胜率由 32.2% 提升到 **37.3%**（224/600）。单人与 3P/4P 模型不变。

**English**
- Updated the 2P co-op model: win rate on the same 600-game A10 evaluation set rose from 32.2% to **37.3%** (224/600). Solo and 3P/4P models are unchanged.

### 开发者变更
- `COOP_2P.snm` 改用 `spirenet_coop_2p_v22_a10_all6` u4185。与 u3805（32.7%）逐局配对 p=0.026。
- 该数字来自固定评估面板，尚未用面板外的新种子复核。与单人专精按席位路由相比（共同的 200 局：37.5% 对 34.5%，p=0.53）差异仍不显著。

## [0.1.2] - 2026-12-23

### 面向玩家（Steam 创意工坊评论区 / ChangeNote）

**中文**
- 修复模型打包缺陷：此前版本导出时缺少事件选项与能力的文本特征表，导致游戏内模型与评测时的模型不一致（影响全部单人与联机模型），现已修复。
- 2P 联机模型更换为基于 SpireNet v2.2 合作架构训练的新版本：A10 盲测 **32.2%**（193/600 局）。
- 更正联机胜率参考：旧的 2P 37.5% 仅来自 24 局小样本；旧的 3P / 4P 数字来自未随包发布的权重。当前随包 `COOP.snm` 的实测值为 4P **66.7%**（16/24 局），3P 尚未单独测试。

**English**
- Fixed a model packaging bug: earlier builds exported models without the text-derived event-option and power feature tables, so the in-game models differed from the evaluated ones (all solo and co-op models were affected).
- New 2P co-op model trained on the SpireNet v2.2 co-op architecture: **32.2%** A10 blind win rate (193/600 games).
- Corrected the multiplayer win-rate reference: the old 2P 37.5% came from only 24 games, and the old 3P / 4P figures came from a checkpoint that was not bundled. The bundled `COOP.snm` measures **66.7%** at 4P (16/24 games); 3P is not benchmarked separately.

### 开发者变更
- `export_spirenet.py` 默认使用仓库内 `fair-localization-eng.json`（未设置 `SPIREHOST_LOCALIZATION` 时机制表原本静默为空），表缺失时直接报错；新增回归测试。
- `COOP_2P.snm` 改用 `spirenet_coop_2p_v22_a10_all6` u3305；纯 .NET 9 推理新增 `coop_control_v1/v2`（`SpireNetModel.V22Coop.cs`）。发布前两个合作模型各用 240 帧真实对局核对，top-1 全部一致（fp16 最大 logit 误差 < 8e-3）。
- 同一批 200 局配对对比：该 2P 模型 31.5%，单人 v2.2 专精按席位路由 34.5%（符号检验 p=0.57，无显著差异）。
- `coop_gate.py` 按胜率的 95% Wilson 置信下界选模，避免小样本偶然高分胜出。
- `package_player_mod.ps1` 支持 Linux/WSL 的 `.venv/bin/python`。

## [0.1.1] - 2026-12-21

### 面向玩家（Steam 创意工坊评论区 / ChangeNote）

**中文**
- 修复事件选项与奖励列表中悬浮概率角标偏移到上一条选项左下角的问题，现在改为显示在当前选项左侧并垂直居中（左侧空间不足时自动回退到选项右侧内部），对应关系更清晰。

**English**
- Fixed floating probability badges overlapping the bottom-left corner of the previous option on stacked Event and Reward buttons; badges now sit vertically centered to the left of each option (falling back inside the right edge if near the left viewport edge).

### 开发者变更
- 新增 `BadgePlacement` 枚举与支持锚点宽高的 `HudGeometry.ClampBadgePosition` 重载（保留原签名向后兼容），在 `SpireUiAnchors` 中为 `DecisionKind.Event` 与非 `Proceed` 的 `DecisionKind.Reward` 启用 `LeftCenter` 布局。
- 新增独立打包与发布文档 [RELEASE.md](docs/RELEASE.md)，汇总只本地打包、只上传 GitHub、只上传创意工坊与一键全量发布命令。
- 补充 `PlayerUxTests` 中 `LeftCenter` 布局与左边缘回退的单元测试。

## [0.1.0] - 2026-12-21

### 面向玩家（Steam 创意工坊评论区 / ChangeNote）

**中文**
- 首个正式版本发布：支持单人与多人联机模式的 AI 提示与自动打牌（`F7` 单步 / `F8` 切换模式 / `F9` 调节速度 / `F10` 折叠面板）。
- **单人内置 SpireNet v2.2 全 6 角色专精模型**（A10 均胜率 **91.83%**：机器人 95.6% / 静默 94.3% / 储君 93.4% / 亡灵 92.1% / 铁甲 91.9% / 愚者 83.7%）。
- **多人联机自动切换至最佳合作强化学习模型**：`COOP.snm`（4P/混合 A10 盲测 **66.7%**）与 `COOP_2P.snm`（2P A10 盲测 **37.5%**），补全队友状态、地图/事件/宝箱投票与本地席位角标过滤。
- 纯 .NET 9 本地推理，零外部依赖，无需安装 Python 或 CUDA。

**English**
- Initial release: AI advisor & auto-play for Solo and Multiplayer Co-op (`F7` Step / `F8` Mode / `F9` Speed / `F10` Collapse).
- **Solo bundles SpireNet v2.2 specialists for all 6 characters** (**91.83%** aggregate A10: Defect 95.6% / Silent 94.3% / Regent 93.4% / Necrobinder 92.1% / Ironclad 91.9% / Fool 83.7%).
- **Multiplayer auto-routes to the best co-op RL checkpoints**: `COOP.snm` (4P/mixed A10 blind **66.7%**) and `COOP_2P.snm` (2P A10 blind **37.5%**), with teammate status, map/event/treasure votes, and local-seat badge filtering.
- Pure .NET 9 local inference with zero external dependencies (no Python or CUDA required).

### 开发者变更
- 完成 SpireNet `v2.2` 纯 .NET 9 全 6 角色移植与数值对齐（`reset_flags=134216475`），并向后兼容 `v2.1` 多人权重（`reset_flags=15131`）。
- 建立基于 `v*` tag 的版本管理、GitHub Actions CI/CD（[ci.yml](.github/workflows/ci.yml)、[release.yml](.github/workflows/release.yml)）与本地发布辅助脚本（当时为 `release.ps1`）。
- 修复 Windows 下 `spirenet_coop_autopilot` / `spirenet_coop_finetune` 启动子进程弹出 `python.exe` 终端窗口的问题。
