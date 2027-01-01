# Changelog

本项目采用 [Semantic Versioning](https://semver.org/) 管理 Mod 版本：
- Mod 代码与功能发版使用 `vX.Y.Z` tag（与 [Sts2AiAutoPlay.json](src/Sts2Rl.PlayerMod/Sts2AiAutoPlay.json) 的 `version` 严格一致），推送 tag 后自动触发 [release.yml](.github/workflows/release.yml)。
- 多人模型包由 [check_spirenet_and_release.py](scripts/check_spirenet_and_release.py) 在本机手动发布，使用 `coop-models-YYYYMMDD-HHmm` tag；上游 SpireNet 与 spire-advisor 版本/提交检查由 [upstream-check.yml](.github/workflows/upstream-check.yml) 每日运行。

每个版本建议包含：
- **面向玩家（Steam 创意工坊公开评论 / ChangeNote）**：通俗易懂的中英双语更新摘要，可直接复制粘贴到创意工坊评论区。
- **开发者变更**：技术改动与验证说明。

## [0.4.1] - 2027-01-01

### 面向玩家（Steam 创意工坊评论区 / ChangeNote）

**中文**
- **联机合作模型更新（400 局 A10 盲测总胜率 88.8%，均层 45.34）**：2P 77.5%（124/160）| 3P 92.0%（92/100）| 4P 99.3%（139/140）。

**English**
- **Updated co-op model (A10 blind eval, 400 games, 88.8% overall, mean floor 45.34)**: 2P 77.5% (124/160) | 3P 92.0% (92/100) | 4P 99.3% (139/140).

### 开发者变更
- 联机模型：`coop-u4078-b28b7dffb862`（`best_coop_4p_a10.pt`，SHA-256 `c5af634c…`，由 `release.py` 锁定并校验 parity）。
- 升级共享核心子模块 `third_party/sts2-ai-core` 至 `c8204c8`（更新 `site/shared/win-rates*.md` 的 `u4078` 胜率），并同步更新全部 10 国语言工坊描述、胜率与 ChangeNote。

## [0.4.0] - 2026-12-29

### 面向玩家（Steam 创意工坊评论区 / ChangeNote）

**中文**
- **联机合作模型更新（400 局 A10 盲测总胜率 85.2%，均层 44.73）**：2P 70.6%（113/160）| 3P 90.0%（90/100）| 4P 98.6%（138/140）。
- **新增游戏内设置界面与卡牌/遗物黑名单**：支持在局内点击面板顶栏的 `设置` 按钮，或在游戏原生“设置”界面点击 `AI 助手设置` 打开同一套设置窗口（主菜单开局前即可预设）；支持按名称或 ID 搜索全量原版与第三方 Mod 卡牌/遗物并一键拉黑（例如商店里的头环 Circlet 或带副作用的 Mod 遗物），也支持在推荐列表上右键快捷拉黑。
- **黑名单生效范围可切换**：可在“仅永久获取（商店、奖励、选牌奖励、宝箱、古神遗物、卡包、多莉镜复制及非战斗选牌）”与“含战斗临时选牌（如发现类三选一）”之间切换；黑名单默认为空，绝不屏蔽已持有卡牌的打出、移除、升级或弃牌，且必选项全命中时自动回退防卡死。
- 与扩展插件 `Sts2AiTeammate` 同步共享同一份黑名单配置；补充创意工坊 10 国语言标签并更新实机介绍视频链接。

**English**
- **Updated co-op model (A10 blind eval, 400 games, 85.2% overall, mean floor 44.73)**: 2P 70.6% (113/160) | 3P 90.0% (90/100) | 4P 98.6% (138/140).
- **In-game Settings window & Card/Relic Blacklist**: Open the same Settings window either from the HUD header (`Set`) during a run or from the game's native Settings screen (`AI Helper Settings`, including on the main menu). Search and toggle any vanilla or third-party modded card/relic by localized name or ID (such as shop Circlets or double-edged mod relics), or right-click an offer row in Top Moves to quick-blacklist it.
- **Configurable blacklist scope**: Switch between "Permanent only" (shop, rewards, card rewards, treasure, Ancient relic offers, bundles, Dolly's Mirror duplication, and non-combat picks) and "Include combat picks" (also blocks temporary in-combat Choose-a-Card offers like Discovery). Starts empty by default, never blocks playing/removing/upgrading/discarding owned cards, and falls back safely when every option on a mandatory screen is blacklisted.
- Automatically synced with the `Sts2AiTeammate` companion add-on via shared core storage; added all 10 Steam Workshop language tags and updated demo video links.

### 开发者变更
- 联机模型：`coop-u2919-b2e090b4fdbc`（`best_coop_4p_a10.pt`，SHA-256 `0ccf1815…`，由 `release.py` 锁定并校验 parity）。
- 升级共享核心子模块 `third_party/sts2-ai-core` 至 `5f4340a`（更新 `site/shared/coop.md` 实机演示视频链接与 `site/shared/win-rates*.md` `u2919` 胜率；保留 `0.4.0-rc.1` 引入的 `CoreApiVersion` `1.3` 与黑名单契约）。
- 创意工坊 `workshop.json` 补齐 10 个官方语言标签；同步更新全部 10 国语言工坊描述（胜率、最近更新与 ChangeNote）及 `README.zh-CN.md`、`site/docs/index.md` 演示视频链接。

## [0.4.0-rc.1] - 2026-12-29

### 面向玩家（Steam 创意工坊评论区 / ChangeNote）

**中文**
- **新增游戏内设置界面与卡牌/遗物黑名单**：支持在局内点击面板顶栏的 `设置` 按钮，或在游戏原生“设置”界面点击 `AI 助手设置` 打开同一套设置窗口（主菜单开局前即可预设）；支持按名称或 ID 搜索全量原版与第三方 Mod 卡牌/遗物并一键拉黑（例如商店里的头环 Circlet 或带副作用的 Mod 遗物），也支持在推荐列表上右键快捷拉黑。
- **黑名单生效范围可切换**：可在“仅永久获取（商店、奖励、选牌奖励、宝箱、古神遗物、卡包、多莉镜复制及非战斗选牌）”与“含战斗临时选牌（如发现类三选一）”之间切换；黑名单默认为空，绝不屏蔽已持有卡牌的打出、移除、升级或弃牌，且必选项全命中时自动回退防卡死。
- 与扩展插件 `Sts2AiTeammate` 同步共享同一份黑名单配置。

**English**
- **In-game Settings window & Card/Relic Blacklist**: Open the same Settings window either from the HUD header (`Set`) during a run or from the game's native Settings screen (`AI Helper Settings`, including on the main menu). Search and toggle any vanilla or third-party modded card/relic by localized name or ID (such as shop Circlets or double-edged mod relics), or right-click an offer row in Top Moves to quick-blacklist it.
- **Configurable blacklist scope**: Switch between "Permanent only" (shop, rewards, card rewards, treasure, Ancient relic offers, bundles, Dolly's Mirror duplication, and non-combat picks) and "Include combat picks" (also blocks temporary in-combat Choose-a-Card offers like Discovery). Starts empty by default, never blocks playing/removing/upgrading/discarding owned cards, and falls back safely when every option on a mandatory screen is blacklisted.
- Automatically synced with the `Sts2AiTeammate` companion add-on via shared core storage.

### 开发者变更
- 升级共享核心子模块 `third_party/sts2-ai-core` 至 `1908692`（`CoreApiVersion` 升至 `1.3`）：新增 `AcquisitionBlacklist`、`BlacklistScope`、`AcquisitionBlacklistCodec`、`SharedAcquisitionBlacklist`、`AcquisitionBlacklistRules`、`SharedModContract.BlacklistFileName` 与 `ModelCatalogHelper`；`SpireUxBanHelper` 新增 `CollectBlacklistBans` / `TryGetQuickBanTarget` 并在 `Reward` 排序规则中忽略已拉黑遗物；同步更新 `site/shared/hud*.md` 说明书。
- 玩家端 Mod：新增双主题独立设置窗口 `SettingsOverlayPanel.cs` 与防御性原生设置页挂接 `GameSettingsHook.cs`；`PlayerAiMod.cs` / `PlayerAiMod.SpireNet.cs` 经 `ModStorage` 读写 `blacklist.json` 并接入推理及跳过奖励预推理屏蔽；`AiModOverlay.cs` 新增顶栏设置入口与推荐行右键快捷拉黑；同步更新全部 10 种语言 `i18n/*.json` 并将英文标题统一为 `AI Helper`。

## [0.3.6] - 2026-12-29

### 面向玩家（Steam 创意工坊评论区 / ChangeNote）

**中文**
- 精简模式下也可拖动面板上下边缘调整推荐条数（1–10 条，默认仍为 1 条，与完整模式分别记忆）。
- 性能优化：减少悬浮角标每帧布局重算与场景树遍历，盘面未变时跳过冗余 HUD/胜率预测重建与重复战斗状态扫描，关闭模式不再每帧空转；同时优化纯 .NET 推理引擎内部投影批处理，4 人合作模型单次推理延迟降低约 10%。

**English**
- Compact mode now lets you drag the top or bottom edge to change how many suggestions it shows (1–10, still 1 by default, remembered separately from the full panel).
- Performance improvements: eliminated per-frame floating badge layout resets and ancestor tree walks, skipped redundant HUD/What-If forecast rebuilds and repeated combat state scans while the screen is unchanged, removed per-frame idle work in Off mode, and batched core .NET inference projections (~10% faster 4P co-op forward passes).

### 开发者变更
- 升级共享核心子模块 `third_party/sts2-ai-core` 至 `5ed8194`：`CoreApiVersion` 升至 `1.2`；新增零 Hook `CombatStateFingerprint`（读取 `player.MaxEnergy`）；`HudPreferences` 新增 `CompactRecommendationCount` / `ActiveRecommendationCount`；`SpireNetModel.Forward` 去重并批量化 `link_own` / `link_rel`、批量化 `phi_var` 与动作评分头（`act_refs` / `act_score1`）并池化 `ctxTerm`；`SpireUiAnchors.TryLocate` 按 `ConditionalWeakTable` 缓存滚动裁剪父节点。
- 玩家端 Mod：`PlayerAiMod.SpireNet.cs` 接入 `CombatStateFingerprint` 在静止战斗盘面下快路径跳过重复 `Scan`；`AiModOverlay.cs` 将 `badge.ResetSize()` 移至 `RenderBadges()` 并缓存角标尺寸、降频每帧语言/收缩检查（含 `SyncExtensionBoxVisibility()`）与脏检查 `PlaceResizeHandles()`、在 `UpdateSpireNetRecommendations` 按状态签名跳过未变更帧的 UI 重建；`NeutralEvaluation.cs` 缓存已完成的 `Collect`/`Deltas`、暴露 `HasPendingWork` 并在不可见时跳过 What-If 批量推理；`PlayerAiMod.cs` 消除 `AiModMode.Off` 下的每帧重复清理并复位 `_hasIdleCombatFp`。
- 新增只读脚本 `scripts/check_release_needed.py`，按各仓库最新正式版 tag 以来的改动判断两个 Mod 是否需要发版；CI 将结果写入运行摘要。

## [0.3.6-rc.1] - 2026-12-29

### 面向玩家（Steam 创意工坊评论区 / ChangeNote）

**中文**
- 精简模式下也可拖动面板上下边缘调整推荐条数（1–10 条，默认仍为 1 条，与完整模式分别记忆）。
- 性能优化：减少悬浮角标每帧布局重算与场景树遍历，盘面未变时跳过冗余 HUD/胜率预测重建，关闭模式不再每帧空转；同时优化纯 .NET 推理引擎内部投影批处理，4 人合作模型单次推理延迟降低约 10%。

**English**
- Compact mode now lets you drag the top or bottom edge to change how many suggestions it shows (1–10, still 1 by default, remembered separately from the full panel).
- Performance improvements: eliminated per-frame floating badge layout resets and ancestor tree walks, skipped redundant HUD/What-If forecast rebuilds while the screen is unchanged, removed per-frame idle work in Off mode, and batched core .NET inference projections (~10% faster 4P co-op forward passes).

### 开发者变更
- 升级共享核心子模块 `third_party/sts2-ai-core` 至 `3acdb35`：`HudPreferences` 新增 `CompactRecommendationCount` / `ActiveRecommendationCount`；`SpireNetModel.Forward` 去重并批量化 `link_own` / `link_rel`、批量化 `phi_var` 与动作评分头（`act_refs` / `act_score1`）并池化 `ctxTerm`；`SpireUiAnchors.TryLocate` 按 `ConditionalWeakTable` 缓存滚动裁剪父节点。
- 玩家端 Mod：`AiModOverlay.cs` 将 `badge.ResetSize()` 移至 `RenderBadges()` 并缓存角标尺寸、降频每帧语言/收缩检查与脏检查 `PlaceResizeHandles()`、在 `UpdateSpireNetRecommendations` 按状态签名跳过未变更帧的 UI 重建；`NeutralEvaluation.cs` 缓存已完成的 `Collect`/`Deltas` 并在不可见时跳过 What-If 批量推理；`PlayerAiMod.cs` 消除 `AiModMode.Off` 下的每帧重复清理。
- 新增只读脚本 `scripts/check_release_needed.py`，按各仓库最新正式版 tag 以来的改动判断两个 Mod 是否需要发版；CI 将结果写入运行摘要。

## [0.3.5] - 2026-12-29

### 面向玩家（Steam 创意工坊评论区 / ChangeNote）

**中文**
- 联机合作模型更新（400 局 A10 盲测总胜率 84.5%，均层 44.78）：2P 65.6%（105/160）| 3P 95.0%（95/100）| 4P 98.6%（138/140）。
- 启动更快、内存更省：游戏启动时不再预加载未游玩的铁甲战士模型，且与扩展插件 [STS2 AI 队友（`Sts2AiTeammate`）](https://github.com/lithegreat/sts2-ai-teammate) 同装时支持共享同一份内存中的多人模型与同局抽牌堆追踪。
- 修复精简模式下未安装扩展插件时面板底部多出一条空白间距的问题，并加固扩展 HUD 异常隔离与切屏后台计算及时取消。
- 创意工坊描述（全部 10 种语言）新增 `STS2 AI 队友` 扩展插件简介。

**English**
- Updated co-op model (A10 blind eval, 400 games, 84.5% overall, mean floor 44.78): 2P 65.6% (105/160) | 3P 95.0% (95/100) | 4P 98.6% (138/140).
- Faster startup and lower memory usage: no longer eagerly loads the Ironclad model at game launch when playing other characters, and shares the in-memory co-op model and per-run draw-pile tracking when co-installed with [STS2 AI Teammate (`Sts2AiTeammate`)](https://github.com/lithegreat/sts2-ai-teammate).
- Fixed an extra blank gap at the bottom of the HUD in Compact mode when no HUD extension is visible, isolated extension callbacks against exceptions, and canceled stale background What-If evaluation batches on screen transitions.
- Added a brief introduction to the `STS2 AI Teammate` companion add-on across all 10 Workshop languages.

### 开发者变更
- 联机模型：`spirenet_coop_universal_a10_all6` `u2647`（`best_coop_4p_a10.pt`，SHA-256 `4b5a150f…`，由 `artifacts/coop_release.json` 选定）。
- 升级共享核心子模块 `third_party/sts2-ai-core` 至 `e995d59`（含 `CoreApiVersion` v1.1、`SharedModContract`、`SharedSnmModelCache`、`RunContext` 同局共享 `DrawPileKnowledge`、`SpireObsBridge` / `HudExtensionRegistry` 异常隔离与 `Sts2Rl.Core.Tests` 反射 ABI 契约测试）。
- 玩家端 Mod：`PlayerAiMod.SpireNet.cs` 接入 `SharedSnmModelCache` 与惰性文件头探测；`AiModOverlay.cs` 隐藏空扩展槽、隔离扩展回调异常并支持同 `Id` 扩展热替换；`NeutralEvaluation.cs` 接入 `CancellationTokenSource` 及时中止过期 What-If 批次。
- 接入双向跨 Mod 兼容性门禁 `scripts/check_teammate_compat.py`（支持 `--build` 双仓联合编译与 PE 审计）并接入 `ci.yml`；`release.py` 支持 `--workshop-only` 与 WSL `cmd.exe` 自动探测。

## [0.3.5-rc.1] - 2026-12-28

### 面向玩家（Steam 创意工坊评论区 / ChangeNote）

**中文**
- 联机合作模型更新（400 局 A10 盲测总胜率 84.5%，均层 44.78）：2P 65.6%（105/160）| 3P 95.0%（95/100）| 4P 98.6%（138/140）。
- 启动更快、内存更省：游戏启动时不再预加载未游玩的铁甲战士模型，且与扩展插件 [STS2 AI 队友（`Sts2AiTeammate`）](https://github.com/lithegreat/sts2-ai-teammate) 同装时支持共享同一份内存中的多人模型与同局抽牌堆追踪。
- 修复精简模式下未安装扩展插件时面板底部多出一条空白间距的问题，并加固扩展 HUD 异常隔离与切屏后台计算及时取消。

**English**
- Updated co-op model (A10 blind eval, 400 games, 84.5% overall, mean floor 44.78): 2P 65.6% (105/160) | 3P 95.0% (95/100) | 4P 98.6% (138/140).
- Faster startup and lower memory usage: no longer eagerly loads the Ironclad model at game launch when playing other characters, and shares the in-memory co-op model and per-run draw-pile tracking when co-installed with [STS2 AI Teammate (`Sts2AiTeammate`)](https://github.com/lithegreat/sts2-ai-teammate).
- Fixed an extra blank gap at the bottom of the HUD in Compact mode when no HUD extension is visible, isolated extension callbacks against exceptions, and canceled stale background What-If evaluation batches on screen transitions.

### 开发者变更
- 联机模型：`spirenet_coop_universal_a10_all6` `u2647`（`best_coop_4p_a10.pt`，SHA-256 `4b5a150f…`，由 `artifacts/coop_release.json` 选定）。
- 升级共享核心子模块 `third_party/sts2-ai-core` 至 `d389e0c`：新增 `CoreApiVersion`（`v1.1`）、`SharedSnmModelCache`（跨 Mod 共享只读 `.snm` 与轻量文件头探测）、`RunContext` 按 `RunState` 共享 `DrawPileKnowledge`、`SpireObsBridge` / `HudExtensionRegistry` 异常隔离与 `Sts2Rl.Core.Tests` 反射 ABI 契约测试。
- 玩家端 Mod：`PlayerAiMod.SpireNet.cs` 接入 `SharedSnmModelCache` 与惰性文件头探测；`AiModOverlay.cs` 隐藏空扩展槽、隔离扩展回调异常并支持同 `Id` 扩展热替换；`NeutralEvaluation.cs` 接入 `CancellationTokenSource` 及时中止过期 What-If 批次。
- 新增跨 Mod 兼容性自动门禁 `scripts/check_teammate_compat.py`（支持 `--build` 双仓联合编译与 PE 审计）并接入 `ci.yml`；`release.py` 支持 `--workshop-only` 与 WSL `cmd.exe` 自动探测。

## [0.3.4] - 2026-12-28

### 面向玩家（Steam 创意工坊评论区 / ChangeNote）

**中文**
- 联机合作模型更新（400 局 A10 盲测总胜率 84.5%）：2P 65.6%（105/160；不含愚者 71.6%，含愚者 52.9%）| 3P 93.0%（93/100；不含愚者 96.0%，含愚者 90.0%）| 4P 100.0%（140/140）。
- 展开模式下可拖动面板上下边缘，调整显示的推荐条数（1–10 条，默认 5 条）。
- 暂不支持标准模式以外的模式（每日挑战、恐惧、极速、自定模式）：面板会用黄色横幅提示建议和胜率可能不可靠，功能照常可用。
- 新增对扩展插件 [STS2 AI 队友（`Sts2AiTeammate`）](https://github.com/lithegreat/sts2-ai-teammate) 的统一 HUD 集成支持：同时安装后共用同一个面板且零重复 DLL/模型，单独使用界面零变化。
- 修复多人联机击败幕末 Boss 后等待队友过幕时反复点禁用“继续”按钮触发 5 次失败自动暂停的问题，以及战斗结束切到过渡态时残留“队友操作中，别急”横幅的问题。

**English**
- Updated co-op model (A10 blind eval, 400 games, 84.5% overall): 2P 65.6% (105/160; without Fool 71.6%, with Fool 52.9%) | 3P 93.0% (93/100; without Fool 96.0%, with Fool 90.0%) | 4P 100.0% (140/140).
- Drag the top or bottom edge of the expanded panel to change how many suggestions it shows (1–10, 5 by default).
- Modes other than Standard (Daily, Dread, Blitz, Custom) are not supported yet: the panel shows a yellow banner saying suggestions and win rates may be unreliable, and keeps working.
- Added unified HUD extension support for the [STS2 AI Teammate (`Sts2AiTeammate`)](https://github.com/lithegreat/sts2-ai-teammate) add-on: when installed together, both mods share a single HUD panel with zero duplicate DLLs or models; zero visual change when used standalone.
- Fixed auto-play repeatedly clicking the disabled Proceed button (tripping the 5-failure auto-pause) while waiting for teammates to advance after an Act Boss in co-op, and cleared stale "Teammate is acting, hold on." banners during screen transitions.

### 开发者变更
- 联机模型：`spirenet_coop_universal_a10_all6` `u2168`（`best_coop_4p_a10.pt`，SHA-256 `ddf5eace…`，由 `artifacts/coop_release.json` 选定）。
- 共享核心抽离至独立子模块 `third_party/sts2-ai-core`（`lithegreat/sts2-ai-core` @ `16f09eb`）：`Sts2Rl.Inference`、`Sts2Rl.SpireObs`（含 `HudTheme`、`InkFrame`、`HudExtensionRegistry`、`SpireUxBanHelper`、`CombatDecision.EnumerateForSeat`）、`Sts2Rl.PeAudit` 与 `third_party/spire-advisor`。
- `ActionQueueActivityClassifier.IsWaitingForActChangeTeammates` 严格校验本机 `_readyPlayers[localSeat]` 后再等待队友过幕，避免普通多人奖励界面进入 `ScanState.Busy`；`AiModOverlay.SetDecisionTransition` 清理过期非错误预览横幅。
- `release.py`：改为先检查、归档、打包，成功后才打 tag 和推送；要求 CHANGELOG 版本小节、文档站同步、已推送且 CI 通过的 `main`；预发布版号默认只发 GitHub。
- 发版与合作模型发布先把权重、训练配置复制到 `artifacts/models/`，再从副本打包；生成训练配置时保存完整配置快照与未提交改动补丁；Python 依赖改由 `uv.lock` 固定。

## [0.3.4-rc.2] - 2026-12-28

### 面向玩家（Steam 创意工坊评论区 / ChangeNote）

**中文**
- 新增对扩展插件 [STS2 AI 队友（`Sts2AiTeammate`）](https://github.com/lithegreat/sts2-ai-teammate) 的统一 HUD 集成支持：同时安装后共用同一个面板（含精简模式同步与双开安全保护），无需重复下载核心 DLL 或多人模型；未安装扩展插件时界面与体验零变化。

**English**
- Added unified HUD extension support for the [STS2 AI Teammate (`Sts2AiTeammate`)](https://github.com/lithegreat/sts2-ai-teammate) add-on: when installed together, both mods share a single HUD panel (including Compact mode sync and co-install safe hooks) with zero duplicate DLLs or models; zero visual change when used standalone.

### 开发者变更
- 共享核心抽离至独立子模块 `third_party/sts2-ai-core`（`lithegreat/sts2-ai-core`）：`Sts2Rl.Inference`、`Sts2Rl.SpireObs`（含 `HudTheme`、`InkFrame`、`HudExtensionRegistry`、`SpireUxBanHelper`、`CombatDecision.EnumerateForSeat`）、`Sts2Rl.PeAudit` 与 `third_party/spire-advisor`。
- `SpireObsBridge` 新增幂等 `EnsureObsHooksInstalled()` 与多提供者 `RegisterRunContextProvider()`；`AiModOverlay` 挂载 `HudExtensionRegistry` 扩展槽并转发 `OnHostCompactChanged`。

## [0.3.4-rc.1] - 2026-12-28

### 面向玩家（Steam 创意工坊评论区 / ChangeNote）

**中文**
- 联机合作模型更新（400 局 A10 盲测总胜率 84.5%）：2P 65.6%（105/160；不含愚者 71.6%，含愚者 52.9%）| 3P 93.0%（93/100；不含愚者 96.0%，含愚者 90.0%）| 4P 100.0%（140/140）。
- 展开模式下可拖动面板上下边缘，调整显示的推荐条数（1–10 条，默认 5 条）。
- 暂不支持标准模式以外的模式（每日挑战、恐惧、极速、自定模式）：面板会用黄色横幅提示建议和胜率可能不可靠，功能照常可用。

**English**
- Updated co-op model (A10 blind eval, 400 games, 84.5% overall): 2P 65.6% (105/160; without Fool 71.6%, with Fool 52.9%) | 3P 93.0% (93/100; without Fool 96.0%, with Fool 90.0%) | 4P 100.0% (140/140).
- Drag the top or bottom edge of the expanded panel to change how many suggestions it shows (1–10, 5 by default).
- Modes other than Standard (Daily, Dread, Blitz, Custom) are not supported yet: the panel shows a yellow banner saying suggestions and win rates may be unreliable, and keeps working.

### 开发者变更
- 联机模型：`spirenet_coop_universal_a10_all6` `u2168`（`best_coop_4p_a10.pt`，SHA-256 `ddf5eace…`，由 `artifacts/coop_release.json` 选定）。
- HUD：尖塔风格下按 `reward_panel.png` 的底部透明留白上移下拖拽条。
- `release.py`：预发布版号默认只发 GitHub（`--workshop` / `--i18n` 显式开启），且不再改写 `workshop.json`。

## [0.3.3] - 2026-12-27

### 面向玩家（Steam 创意工坊评论区 / ChangeNote）

**中文**
- 创意工坊标题标明支持单人与联机。
- 修复多人联机（尤其是 4 人房）多处卡住的问题：卡在“队友操作中，别急”不再行动；本地刚选完牌时队友结束战斗后整局不再响应；队友在宝箱房拿到带选牌效果的遗物时本地无法继续。
- 队友在战斗中选牌（打牌、药水、遗物/能力触发）或模型建议让先时，面板灰色预览并最多等待 10 秒，超时自动继续，按 `F7` 或点击推荐行可立即跳过。
- 地图、共享事件与宝箱遗物投票后静默等待队友，不再反复点击、刷地图 Ping、改投或覆盖你手动选的路线。
- 事件分票与宝箱猜拳动画期间不再空点按钮导致自动模式暂停。
- AI 计算更快、更省内存：内置模型加载内存减少一半以上，战斗中单次计算耗时约减少四成。

**English**
- The Workshop title now states Solo and Co-op support.
- Fixed several co-op hangs (especially with 4 players): getting stuck on "Teammate is acting, hold on."; no response for the rest of the run after a teammate ended combat right after your card selection; being unable to proceed while a teammate picked cards from a treasure relic.
- While a teammate chooses cards in combat (from cards, potions, relics or powers) or the AI suggests letting them go first, the panel shows a greyed preview and waits up to 10s, then continues; press `F7` or click a suggestion to skip.
- After voting on the map, a shared event or a treasure relic, auto-play now waits quietly instead of re-clicking, spamming map pings, switching its vote or overriding your manual pick.
- Auto-play no longer pauses itself by clicking disabled buttons during split-vote and treasure rock-paper-scissors animations.
- Faster and lighter AI: the bundled models use less than half the loading memory, and each in-combat prediction is about 40% faster.

### 开发者变更
- 推理引擎：Transformer Block 的 int8 权重常驻内存，SIMD 寄存器内即时解包（W8A32），`.snm` 格式不变。i5-14600KF 实测 IRONCLAD v2.2 加载分配 80.7 → 38.2 MB、单帧 12.4 → 6.7 ms。
- 联机等待与投票逻辑见下方 0.3.3-rc.1 ～ rc.3。
- 新增 `scripts/launch_local_coop.py` 本地 ENet 联机测试脚本与 Sidecar 控制模块自动化设计文档。
- `release.py` 上传时把源 `workshop.json` 的标题同步到工坊工作区。
- 训练与模组解耦：`.snm` 导出器与代码生成器移到新包 `python/sts2_export`（命令改为 `python -m sts2_export.<模块>`），模组端不再引用训练包 `sts2_rl`。
- `coop_gate` 把选中的合作模型写入发布清单 `artifacts/coop_release.json`，打包与发版脚本只读清单（没有清单时使用固定的 Universal 权重；清单过期则报错），新增 `--coop-manifest`。
- 自动驾驶不再写入 `dist/`，试玩新模型需运行 `package_player_mod.py`。

## [0.3.3-rc.3] - 2026-12-27

### 面向玩家（Steam 创意工坊评论区 / ChangeNote）

**中文**
- 联机让先等待与队友战斗内选牌等待（包含打牌、用药水、遗物/能力触发的所有选牌）统一改为 **10 秒可跳过等待**，等待期间面板、推荐行、角标与高亮框统一显示为灰色预览（队友选牌时提示 **“队友烧脑中，别急”**，模型建议让先时提示 **“等队友先出”**），10 秒超时自动继续，也可随时按 `F7` 或直接点击推荐行立即跳过。
- 本预发布包为调试日志构建（`--debug`），会将等待原因与主线程耗时写入 `godot.log`，方便联机问题复现与排查。

**English**
- Unified Co-op Yield and all in-combat teammate card selections (from cards, potions, relics, or powers) into a **10s skippable wait**; while waiting, the HUD, recommendation rows, tags, and highlight frames all stay in greyed preview mode (showing **"Teammate is thinking hard, hold on"** during card selection or **"Waiting for ally"** during Co-op Yield), releasing automatically after 10s or immediately via `F7` / clicking a recommended move.
- This pre-release is built with diagnostic logging (`--debug`), writing wait reasons and tick timings to `godot.log` to aid co-op troubleshooting.

### 开发者变更
- `CoopYieldGuard`：将 `DefaultTimeoutMs` 调整为 `10000ms`（10s），将参数统一为 `choosingTeammateSeat`，对任意战斗中选牌队友优先触发带倒计时的可跳过等待（`TeammateActionIndex = -1`）。
- `ActionQueueActivityClassifier` / `Scanner.cs` / `Rooms.cs`：战斗中任意远程队友 `GatheringPlayerChoice` 统一交由 `CoopYieldGuard`（`ScanResult.ChoosingTeammateSeat`）处理，仅实际执行中的动作保持无超时 `Preview`；本地单动作（如仅剩 `EndTurn`）在队友选牌时同样走 `CoopYieldGuard`。
- `AiModOverlay.cs` / `PlayerAiMod.SpireNet.cs` / `HudStrings.cs` + 10 国语言 `i18n/*.json`：新增 `StatusTeammateThinking`（中文“队友烧脑中，别急 ({0:0.0}s) [F7 跳过]”）与 `previewAllowsStep` 参数，在队友选牌等待期间保持灰显预览且允许 `Step [F7]` 与推荐行点击跳过；同步更新文档、工坊 10 国语言描述中的超时时间与单元测试。

## [0.3.3-rc.2] - 2026-12-27

### 面向玩家（Steam 创意工坊评论区 / ChangeNote）

**中文**
- 进一步加固多人联机（尤其是 4 人房）稳定性：
  - 修复本地刚选完牌时队友恰好结束战斗导致选牌状态永久残留、整局不再响应的问题；
  - 修复队友在宝箱房拿到带选牌效果的遗物时阻塞本地继续前进的问题；
  - 联机地图、共享事件与宝箱选遗物投票后等待队友期间，只要本地席位已投出票（无论由 AI 自动投出还是玩家手动选择），自动模式即静默等待，不再每 0.5–1.5 秒重复点击/刷屏地图 Ping、在多个节点间反复重选，或覆盖玩家手动选好的路线；
  - 共享事件分票动画与 4 人宝箱猜拳动画期间不再空点按钮导致误触发 5 次失败自动暂停；
  - 队友在战斗中打开选牌界面（如 *Survivor* 弃牌）期间正常显示灰色预览与“队友操作中，别急”，选完或战斗结束立刻恢复；队友由遗物/能力触发选牌时不再误触发 6.5 秒联机让先等待。
- 本预发布包为调试日志构建（`--debug`），会将等待原因与主线程耗时写入 `godot.log`，方便联机问题复现与排查。

**English**
- Further hardened multiplayer co-op stability (especially in 4-player runs):
  - Fixed a softlock where ending combat via a teammate right after finishing a local card selection could leave an orphaned selection prompt stuck for the rest of the run;
  - Fixed a teammate obtaining a card-selecting relic in a treasure room blocking the local player's Proceed button;
  - On co-op shared vote screens (map, shared events, treasure relic picking), once the local seat has cast a vote (whether by AI or manually by the player), auto-play now waits quietly for teammates instead of re-clicking / spamming map pings, oscillating between nodes, or overriding the player's manual pick;
  - Avoided clicking disabled buttons during shared-event split-vote animations and 4-player treasure rock-paper-scissors animations so they never trip the 5-failure auto-pause circuit breaker;
  - Kept the greyed "Teammate is acting, hold on." preview while a teammate is actively choosing cards in combat (e.g. *Survivor* discard), clearing immediately once the choice finishes or combat ends, and excluded teammates paused on relic/power card selection from triggering 6.5s Co-op Yield waits.
- This pre-release is built with diagnostic logging (`--debug`), writing wait reasons and tick timings to `godot.log` to aid co-op troubleshooting.

### 开发者变更
- `ActionQueueActivityClassifier`：战斗中队友队列队首处于 `GatheringPlayerChoice` 时仍保持 `TeammateBusy`（显示“队友操作中，别急”预览直至选完或战斗结束），同时忽略 `ActionExecutor.IsRunning == false` 时的陈旧 `CurrentlyRunningAction` 与非战斗阶段的残留战斗动作。
- `upstream_patches.xml`（`Game/Capture.cs`）：`SelectionPrompt` 记录创建时的 `CombatState`，`SelectionCapture.TopFor` 通过 `ActionQueueActivityClassifier.IsPromptAlive` 自动清理远端队友 prompt、所属战斗已结束/切换的战斗 prompt，以及 `ChoiceContext` 关联 `GameAction` 已为 `Canceled`/`Finished` 的孤儿本地 prompt；`AsyncActivityTracker.AfterRelicObtain` 仅追踪本地玩家的 `RelicCmd.Obtain` 任务。
- `PlayerAiMod.SpireNet.cs` + `ActionQueueActivityClassifier.ShouldWaitAfterLocalCoopVote`：在 `Auto` 与 `Ask` 路径消费 `SeatVotes`，只要本地席位已在联机共享投票（地图、共享事件、宝箱遗物）投出票即静默等待队友（彻底消除地图 Ping 刷屏、本地投票标志进入观测导致的 A↔B 反复重选、以及覆盖玩家手动改票），同时保留地图非战斗用药与 `F7`/手动改票，并跳过 `SpireNetCycleGuard` 对联机共享投票帧的菜单循环追踪。
- `Scanner.cs`：事件房与宝箱房（选遗物及 Proceed 阶段）新增 `Assist.Clickable` 控件就绪校验；新增 `IsSeatGatheringChoice` 供 `Rooms.cs` 在构造 `CoopYield` `activeTeammates` 时跳过正在选牌的队友。
- `scripts/launch_local_coop.py`：新增跨平台本地 2P–4P ENet 联机启动脚本（默认 `--fastmp host_standard` + Steam 存档，自动轮询 `UDP :33771` 就绪后再启动客户端）。
- `tests/Sts2Rl.Tests/PlayerUxTests.cs` & `python/tests/test_release_scripts.py`：补充 `IsPromptAlive`、`ShouldWaitAfterLocalCoopVote` 与 `launch_local_coop.py` 单元测试。

## [0.3.3-rc.1] - 2026-12-27

### 面向玩家（Steam 创意工坊评论区 / ChangeNote）

**中文**
- 修复多人联机（尤其是 4 人房）中偶发卡在“队友操作中，别急”状态、导致战斗内外都不再自动或手动执行操作的问题（例如队友正在选牌时战斗结束或房间切换，导致残留的远端选牌/动作状态一直被误判为队友仍在操作）；队友停在选牌界面思考或各自处理独立事件选项时也不再阻塞本地操作。
- 本预发布包为调试日志构建（`--debug`），会将等待原因与主线程耗时写入 `godot.log`，方便联机问题复现与排查。

**English**
- Fixed a co-op issue (especially in 4-player runs) where the mod could get stuck in "Teammate is acting, hold on." and stop acting both in and out of combat (for example when combat ended while a teammate still had a card-selection prompt open, leaving stale remote choice/action state); teammates thinking on card-selection screens or resolving independent out-of-combat event choices no longer block local actions.
- This pre-release is built with diagnostic logging (`--debug`), writing wait reasons and tick timings to `godot.log` to aid co-op troubleshooting.

### 开发者变更
- 新增纯托管 `ActionQueueActivityClassifier`（`src/Sts2Rl.Inference/ActionQueueActivityClassifier.cs`），并在 `Scanner.cs` / `Rooms.cs` 中替换原 `Quiet` / `OnlyTeammatesBusy`：仅在 `ActionExecutor.IsRunning && CurrentlyRunningAction.State == Executing` 时信任 `CurrentlyRunningAction`（规避游戏 `PauseForPlayerChoice` / `CombatEnded` 取消动作后未清空该字段的缺陷），按 `ActionQueueSet.GetReadyAction()` 同等语义跳过队友队首 `GatheringPlayerChoice` 与非当前阶段可运行动作，并补充 `ActionQueueActivityClassifierTest`。
- 更新 `upstream_patches.xml` 对 `Game/Capture.cs` 的补丁：`SelectionCapture.TopFor(Player)` 仅保留并返回本地玩家的未完成 `SelectionPrompt`，不再保留或以远端队友 prompt 触发 `Preview`（彻底根治 `PlayerChoiceSynchronizer.WaitForRemoteChoice` 在战斗结束/断线时永不完成导致的整局锁死）。
- `Scanner.cs` 事件房选项检查改为仅核对本地玩家的 `EventSynchronizer._playerEvents[slot].lastOptionTask`，不再因队友事件选项未完成而锁入 `Preview`。

## [0.3.2] - 2026-12-27

### 面向玩家（Steam 创意工坊评论区 / ChangeNote）

**中文**
- HUD 新增贴合《杀戮尖塔 2》原版卡牌奖励/战利品界面画风的**尖塔**主题（复用游戏内建羊皮卷丝带横幅与弧线按钮排布、右飘耳折叠扣、双层手绘破边奖励边框与深色内底、碧青/鎏金奖励条目按钮、尖头六边形按钮与分语言原版字体），并完整保留原版**经典**主题；新用户默认尖塔风格，已有旧版设置的老用户更新后自动保持经典风格，在面板标题栏点击 `尖塔` / `经典` 即可一键实时切换并自动保存。
- 优化手绘墨线高亮框的抗锯齿与曲线采样精度，消除斜边与圆角处的锯齿感，并修复拖拽手牌时高亮框与角标消失的问题。

**English**
- Added a native *Slay the Spire 2* Card Reward / Rewards-styled **Spire** HUD theme (using the game's curved parchment ribbon banner with right-ear collapse clasp, two-layer torn-edge reward frame & darkened backing, teal/gold reward rows, pointed hexagonal buttons, and localized game fonts) while preserving the original **Classic** theme; fresh installs default to Spire while existing users with saved settings stay on Classic after updating, and you can switch live anytime from the HUD header (`Spire` / `Classic`, saved automatically).
- Improved hand-drawn highlight frame antialiasing and curve sampling density to eliminate jagged edges on rotated cards and rounded corners, and fixed the highlight frame and badge disappearing while dragging a hand card.

### 开发者变更
- `HudPreferences` 新增可空 `HudStyle? Style`（`Spire` / `Classic`）：无配置文件（新用户）默认 `Spire`，已有不含 `Style` 字段的旧版 `hud_settings.json`（老用户）自动迁移保留 `Classic`，越界枚举值清洗回落 `Spire`；`HudStrings` 与全部 10 国语言 `i18n/*.json` 补齐 `StyleButton.*` 与 `StyleTooltip`。
- `HudTheme` 与 `AiModOverlay` 支持双主题全组件热切换（双层 `reward_panel.png` 外框+翻转压暗内底、按实测 `reward_banner.png` 弧线与切线排布丝带控件、折叠扣挂至右飘耳覆盖层、`Lanczos` 缩放九宫格 `reward_item_button.png` / `reward_skip_button.png`，折叠态仅保留羊皮丝带横幅，分语言私有 `FontVariation` 回退链，资源缺失时自动退化为程序化样式）。
- `InkFrame` 改用共享 Mipmap 柔边透明渐变 `ImageTexture`（`LinearWithMipmaps`）替代 `Line2D.Antialiased`，并加密曲线顶点采样（步长 `3.5px`、最少 96 点、`RoundPrecision = 12`）；`SpireUiAnchors.FindControlForAction` 在战斗出牌锚点查询中回退调用 `NPlayerHand.GetCardHolder(card)` 覆盖 `_holdersAwaitingQueue` 中正在拖拽的手牌，`AiModOverlay` 同步补齐 `IsQueuedForDeletion()` 防护。

## [0.3.1] - 2026-12-27

相关反馈：#2（本版包含满栏换药、商店/事件丢药限制、联机营火治疗队友；取回手牌的推荐尚未改变，内置 v2.2 权重未启用 `draw_top_select_v1`）。

### 面向玩家（Steam 创意工坊评论区 / ChangeNote）

**中文**
- 最推荐的操作（出牌、按钮、地图节点、商品、药水等）用手绘墨线风格的金圈标出；手牌高亮圈随牌遮挡，不再穿透压在上面的牌；推荐丢弃药水时，药水栏图标直接标红提示。
- 拿起指向性的牌或使用药水选目标时，在敌人和联机队友身上显示推荐概率，并高亮最推荐的目标；联机营火支持推荐并执行治疗队友（愈合），队友身上的愈合概率只在点击愈合选目标时出现。
- 联机合作模型继续微调升级（400 局 A10 盲测总胜率 82.0%）：2P 60.6%（97/160；不含愚者 67.9%，含愚者 45.1%）| 3P 91.0%（91/100；不含愚者 96.0%，含愚者 86.0%）| 4P 100.0%（140/140；不含愚者 100.0%，含愚者 100.0%）。
- 联机队友操作期间面板和角标不再消失，改为灰色预览显示并提示“队友操作中，别急”，等队友结算完再自动出手；同时支持联机双方并发选牌不互相遮挡。
- 队友提示和告警改到推荐行下方，推荐行位置固定，不用移动鼠标就能连续点击；修复提示消失后面板有时不缩回。
- 修复药水栏已满且战后奖励有新药水时无法推荐丢弃旧药水换新药水的问题，并在丢药时估算完整换药（丢旧得新）的胜率变化；完善商店、事件与奖励界面的无意义丢药过滤（保留腰带扣、精致蕨叶、石化蟾蜍、混沌药水等合理例外，并避免刚买的药水被立刻丢弃）。
- 修复宝箱遗物高亮框和角标位置偏移，以及药水弹窗“饮用”角标压在“丢弃”按钮上的问题。
- 补齐毒杀安全直结回合、提琴×赌博筹码 0 弃牌保护、多莉之镜禁复制诅咒，以及奖励页捡遗物后对已跳过选牌的静默预判（仍跳过时不再反复重开界面）。

**English**
- The top recommended action (card, button, map node, shop item, potion, etc.) is now circled in a hand-drawn gold ink stroke; hand card frames are occluded naturally by overlapping cards on top, and recommended potion discards mark the potion bar icon in red.
- Picking up a targeted card or aiming a potion now shows AI probabilities on each enemy or co-op teammate with the best target highlighted; co-op rest sites support recommending and executing Mend on teammates (teammates are tagged only while choosing whom to Mend).
- Updated co-op model (A10 blind eval, 400 games, 82.0% overall): 2P 60.6% (97/160; without Fool 67.9%, with Fool 45.1%) | 3P 91.0% (91/100; without Fool 96.0%, with Fool 86.0%) | 4P 100.0% (140/140; without Fool 100.0%, with Fool 100.0%).
- Fixed the panel and tags disappearing while a co-op teammate is acting: they now keep updating in greyed preview mode with a "teammate is acting" note while auto-play waits, and concurrent co-op card selection prompts no longer shadow each other.
- Teammate notes and alerts now show below the recommendations so click targets stay put; fixed the panel sometimes not shrinking back after a note disappears.
- Fixed full-belt potion swapping on reward screens with full swap (discard + acquire) win rate change forecasts, and tightened pointless potion-discard filtering across reward, shop, and event screens (preserving Belt Buckle, Delicate Frond, Petrified Toad, and Entropic Brew exemptions and preventing immediate discard of potions bought on the same shop visit).
- Fixed highlight frame and tag offsets on treasure chest relics and fixed the potion popup's drink tag covering the discard button.
- Added safe guaranteed poison-lethal instant EndTurn, Fiddle × Gambling Chip 0-discard safeguard, Dolly's Mirror anti-Curse copy ban, and post-relic 1-step pre-inference for skipped card rewards.

### 开发者变更
- 新增手绘墨线高亮控件 `InkFrame`（手牌框挂载至 `NHandCardHolder` 实现自然遮挡，隐藏时归还 `_frameRoot`）；`SpireUiAnchors` 新增 `CollectTargeted` / `HeldModel` / `ForTargets`，修复宝箱遗物锚点（`Relic.Icon`）、卡包选择锚点（`NCardBundle.Hitbox`）与药水弹窗按钮角标定位。
- `Scanner` 在仅队友动作/选择导致忙碌时（`OnlyTeammatesBusy` / `SelectionCapture.TopFor`）生成 `ScanResult.Preview` 决策：不含队友动作、不修改 `SpireCycleGuard` / `CoopYield` / 购药追踪状态、不派发，`FilterExtraBans` 兜底保留至少一个合法动作。
- 新增 `Sts2Rl.Inference/PotionDiscardGuard.cs`（含 `ShopPotionPurchaseTracker`）与 `PlayerUxGuard.cs` / `UxGuardTables.g.cs`，对齐上游 SpireAdvisor v1.9.0 `ux_guard.py` / `cycle.py`；`DeckWhatIf.cs` 满栏丢药在奖励/商店界面估算“丢旧得新”整体换药变化。
- `RoomDecisions.Rest` 放开 `MendRestSiteOption` 并按上游训练协议为每位队友生成独立动作（`aux = targetSeat`），同步补齐 `Labels.cs`、`SpireUiAnchors.cs` 与 `CoopRestAssist.cs`。
- 为 `export_spirenet.py` 与纯 .NET 9 推理引擎（`SpireNetModel.V22DrawTopSelect.cs`）完整移植上游 `draw_top_select_v1` 模块，并在 `test_spirenet_parity.py` 验证与 PyTorch fp32 数值强一致。
- 建立 `third_party/spire-advisor` 最小化复用与防漂移体系：`.csproj` 直接链接 28 个未改动上游文件，`UpstreamPatch.targets` + `upstream_patches.xml` 编译期精确锚点修补 12 个上游文件（含 `HostSrc`、`Game/Assist.cs`、`Game/Capture.cs`），新增 `schemas/spirenet/spire_advisor_sync.json`、`scripts/sync_spire_advisor.py`、`python/sts2_rl/codegen_ux_guard.py`、`test_ux_guard_sync.py` 与每日 `upstream-check.yml`。
- 新增 SpireNet-Universal 多人统一微调配置（`full_universal_wsl` / `full_2p_universal_wsl`），支持 6 教师仅单人锚点蒸馏、`random_ban_input`、3P/4P 防退化评估守卫、CUDA 显存防碎片设置与按写入时间自动清理里程碑/崩溃/AB 检查点；内置随包 `COOP.snm` 升级至 `u701`（400 局盲测 82.0%，C# fp32 对齐误差 `4.77e-7`）。

## [0.3.0] - 2026-12-26

### 面向玩家（Steam 创意工坊评论区 / ChangeNote）

**中文**
- 选牌奖励、商店、宝箱、古神事件、营地等界面的选项旁带正负号的百分数，表示选它之后胜率比现在高或低多少（估算值）：卡牌、遗物、药水、删牌、升级、附魔、变化（期望值）、丢弃药水（战斗中也有）、回复、重掷（期望值），以及营地的锻炼、添火、烹饪（最高）、克隆等。跳过/离开标“基准”，其他数值就是相对它的变化。标“最高”的删牌、锻造、烹饪要选中最合适的牌才达到该值，标“期望”的重掷、变化是平均值。拾取时有额外效果的遗物不显示。
- 非战斗界面的胜率不再计入尚未做出的选择，当前胜率加上选项的胜率变化通常就是选完后的胜率。
- 胜率角标和概率角标可分别开关；可点击的按钮用单独的颜色，和只读信息区分开。
- 药水图标下方和药水弹窗的饮用/投掷按钮旁显示 AI 推荐使用这瓶药水的概率。
- 修复升级、删牌界面多张打击和防御只有一张有角标、悬停时角标跳到别的牌上，以及滚动后角标堆在屏幕顶部的问题。
- 胜率旁显示最近一步操作带来的胜率变化（胜率、局势分、预计血量的颜色按各地股市习惯，中文界面红涨绿跌）。
- 胜率变化的显示阈值可在面板上调整（默认 0.3 个百分点）。
- 遇到模型没见过的牌（游戏新增或其他 Mod 添加）时，面板会显示警告并列出牌名。
- 使用不支持的自定义角色时（单人或联机），面板显示“不支持当前角色”，不再一直显示“等待下一步操作”。
- 减少卡顿：面板和角标只在内容变化时重绘样式，切换角色时模型在后台加载。
- 修复点“继续游戏”载入存档时日志中的报错。
- 等待下一步时面板不再清空，仍可查看胜率等信息。
- 联机合作模型大幅加强（SpireNet-Universal，支持 2～4 人）。联机胜率和剩余层数已为新模型重新训练；联机现在也显示各选项的胜率变化。

**English**
- Options on card rewards, shop, treasure, ancient events and rest sites show the estimated win rate change as a signed percentage: cards, relics, potions, removal, upgrades, enchantments, transforms (expected value), discarding a potion (also in combat), healing, reroll (expected value), and the other rest site actions such as lifting, kindling, cooking ("best") and cloning. Skip/leave is tagged "base", the point the other changes are measured from. "best" marks removal, smithing and cooking values that assume the best cards; "avg" marks the reroll and transform averages. Relics with a pickup effect show none.
- Outside combat the win rate no longer counts choices not yet made, so current win rate plus an option's change is usually what you see afterwards.
- Win rate tags and probability tags have separate switches; clickable buttons have their own color, unlike read-only figures.
- How likely the AI is to use a potion shows under its icon and next to the popup's use/throw button.
- Fixed upgrade and removal screens tagging only one Strike or Defend, tags jumping to another card on hover, and tags piling up at the top after scrolling.
- The win rate now shows how much the latest step changed it (win rate, value and HP colors follow the local stock market convention; green up, red down in English).
- The smallest win rate change to show is adjustable on the panel (default 0.3 points).
- The panel now warns you and lists the names when it sees cards the model does not know (new game cards or cards from other mods).
- Playing an unsupported custom character (solo or co-op) now shows "Current character is not supported" instead of waiting forever.
- Fixed errors logged while loading a saved run ("Continue").
- The panel no longer empties while waiting for the next step; win rate and other figures stay visible.
- Less stutter: the panel and badges only restyle when something changes, and models load in the background when you switch characters.
- Much stronger co-op model (SpireNet-Universal) for 2–4 players. The co-op win rate and remaining floors are retrained for it, and co-op now shows per-option win rate changes too.

### 开发者变更
- `.snm` 加载与前向推理提速（并行解码权重、批量输入投影、缓冲池与 SIMD），测试程序新增 `--bench-snm` 测速。
- 模型加载失败时 HUD 显示错误且不再反复重试。
- 胜率变化角标扩展到遗物、药水、特殊卡牌、卡组包、回复、删牌/升级服务与奖励（取最优）、重掷（公开卡池期望）、附魔、变化（删牌与随机得牌两部分相加）、丢弃药水、营地选项（挖掘除外，编码器假设状态另覆盖最大生命）和跳过：`DeckWhatIf` 输出按选项分组的假设变化，编码器的假设状态覆盖血量、遗物和药水槽；重写 `AfterObtained` 的遗物不预估。
- 角标按动作定位到同一张牌的所有节点，每帧跟随控件，滚出 `NCardGrid` 或裁剪区域后隐藏；胜率与概率角标分开开关（旧的单一开关设置沿用到两者）。
- 诊断日志（主线程耗时、等待原因）默认编译掉；`package_player_mod.py --debug` / `release.py --debug` 才包含。
- 内置合作权重改为 [SpireNet-Universal](https://github.com/plebrother/spirenet-universal)（MIT），由 [universal_release.json](schemas/spirenet/universal_release.json) 固定来源与 SHA-256（权重取自子模块 `third_party/spirenet-universal`），`coop_gate` 把它作为 `COOP` 槽候选；缺失或哈希不符时打包直接报错。2P 旧模型因此不再打包，安装脚本会删除残留的 `COOP_2P.snm`。
- 该权重原有的胜率头与层数头在多人帧上不可用，已用 `coop_outcome_heads` 冻结主干重训：小权重 `schemas/spirenet/universal_outcome_head.pt` 由清单固定 SHA-256，打包导出时套到通用权重上。联机只给本地座位的选项标胜率变化；模拟器方向检查见 [SPIRENET_COOP](docs/SPIRENET_COOP.md) 第七节。
- 自动驾驶只在 `coop_gate` 会打包新最佳模型时才写入 `dist/` 的 Mod 目录。

## [0.2.2] - 2026-12-25

### 面向玩家（Steam 创意工坊评论区 / ChangeNote）

**中文**
- 大幅降低 CPU 占用：画面不变时（如停在地图界面）不再反复推理；单次推理最多使用 4 个线程。AI 决策结果不变。
- 修复联机时把药水或牌用给队友的推荐也显示为“自己”：现在显示队友名字。

**English**
- Much lower CPU usage: an unchanged screen (e.g. sitting on the map) is no longer re-inferred, and each inference uses at most 4 threads. AI decisions are unchanged.
- Fixed co-op recommendations showing "self" when a potion or card targets a teammate: they now show the teammate's name.

### 开发者变更
- 新增 `SpireNetPredictionCache`：按模型实例、帧内容哈希与禁用动作缓存上一次预测，命中时 HUD 复用结果与耗时。此前静态画面每 150ms 重复推理一次。
- `SpireNetModel.Forward` 的三处 `Parallel.For` 限为 4 个 worker，每个 worker 复用一组缓冲区。地图帧实测（20 线程 CPU、铁甲战士 int8）：单次 CPU 时间约 190 → 130 ms，分配 7.5 → 1.0 MB，单次耗时约 28 → 39 ms，输出逐位一致。

## [0.2.1] - 2026-12-24

### 面向玩家（Steam 创意工坊评论区 / ChangeNote）

**中文**
- 模组体积缩小约三分之一（约 359 MB → 233 MB）。
- 本模组要求 public-beta 测试分支（游戏 v0.115.0 及以上），不支持正式版：旧版游戏会提示版本不支持，不再报 ReflectionTypeLoadException 异常。

**English**
- The mod is about a third smaller (roughly 359 MB → 233 MB).
- The mod requires the public-beta branch (game v0.115.0 or later); the default branch is not supported. Older versions report it as unsupported instead of throwing ReflectionTypeLoadException.

### 开发者变更
- 打包默认 `--dtype int8`：Transformer 块矩阵按行量化为 int8（fp16 缩放系数），其余矩阵仍为 fp16；`.snm` 权重 dtype 新增 `2`，纯 .NET 端加载时还原为 float，推理路径不变。8 个模型合计 340 MB → 220 MB。
- 与原 fp16 模型在相同局面上对比（评估种子域，每个模型约 2300–2500 个有效决策）：贪心动作一致率 99.8–99.96%，胜率预测平均偏差 ≤0.03 个百分点，没有原模型置信度 >80% 却改选的情况。未做胜率对局测试。

## [0.2.0] - 2026-12-24

### 面向玩家（Steam 创意工坊评论区 / ChangeNote）

**中文**
- 面板新增精简模式：点标题栏的“精简”按钮后只显示排名第一的推荐操作（标题栏保留胜率和透明度按钮），点“完整”切回；选择会自动记住。
- 移除“防呆”按钮，防呆保护现在始终开启。
- 修复胜率等数值偶尔显示为默认 50% 的问题。
- 修复点击透明度按钮后面板看起来没有变化的问题。
- 透明度新增 50% 档位。
- 点击标题栏的模式标签即可切换模式（右键反向）。
- 面板和推荐动作名称支持 10 种语言（新增德、法、日、韩、葡(巴西)、俄、西语）；繁体中文的动作名称不再显示为简体。中文和英文以外的语言为 AI 翻译。

**English**
- New compact mode: press “Mini” in the panel title bar to show only the top recommended move (the title bar keeps the win rate and opacity button), “More” to switch back. The choice is remembered.
- Removed the “Guard” button; the safety guards are now always on.
- Fixed win rate and other numbers occasionally showing a placeholder 50%.
- Fixed the opacity button appearing to do nothing while the cursor was on the panel.
- Added a 50% opacity level.
- Click the mode label in the title bar to switch modes (right-click goes back).
- The panel and move names now come in 10 languages (adds German, French, Japanese, Korean, Brazilian Portuguese, Russian and Spanish); Traditional Chinese move names no longer show in Simplified Chinese. Languages other than Chinese and English are AI translations.

### 开发者变更
- `HudPreferences` 新增持久化字段 `Compact`；精简模式下仍保留空闲状态与告警/让先横幅。
- 修复胜率等指标偶尔显示默认值 50% / 0 的问题：只有一个合法动作时不做推理，面板改为沿用上一次模型评估（没有则显示 `-`）。
- HUD 文案从代码内联改为按游戏语言代码加载的 `data/i18n/*.json`（经 `ModStorage`，缺项回退英文）；顺带修复推荐项悬停提示的百分比格式错误。
- `Labels` 的固定词改为经 `Labels.Translate` 取 `Label.*` 词条，删除中英开关与无调用方的角色名函数。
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
