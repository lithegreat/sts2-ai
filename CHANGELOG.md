# Changelog

本项目采用 [Semantic Versioning](https://semver.org/) 管理 Mod 版本：
- Mod 代码与功能发版使用 `vX.Y.Z` tag（与 [Sts2AiAutoPlay.json](src/Sts2Rl.PlayerMod/Sts2AiAutoPlay.json) 的 `version` 严格一致），推送 tag 后自动触发 [release.yml](.github/workflows/release.yml)。
- 每周自动多人模型包继续由 [check_spirenet_and_release.ps1](scripts/check_spirenet_and_release.ps1) 使用 `coop-models-YYYYMMDD-HHmm` tag 发布。

每个版本建议包含：
- **面向玩家（Steam 创意工坊公开评论 / ChangeNote）**：通俗易懂的中英双语更新摘要，可直接复制粘贴到创意工坊评论区。
- **开发者变更**：技术改动与验证说明。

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
- 建立基于 `v*` tag 的版本管理、GitHub Actions CI/CD（[ci.yml](.github/workflows/ci.yml)、[release.yml](.github/workflows/release.yml)）与本地发布辅助脚本（[release.ps1](scripts/release.ps1)）。
- 修复 Windows 下 `spirenet_coop_autopilot` / `spirenet_coop_finetune` 启动子进程弹出 `python.exe` 终端窗口的问题。
