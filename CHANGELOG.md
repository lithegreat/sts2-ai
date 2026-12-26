# Changelog

本项目采用 [Semantic Versioning](https://semver.org/) 管理 Mod 版本：
- Mod 代码与功能发版使用 `vX.Y.Z` tag（与 [Sts2AiAutoPlay.json](src/Sts2Rl.PlayerMod/Sts2AiAutoPlay.json) 的 `version` 严格一致），推送 tag 后自动触发 [release.yml](.github/workflows/release.yml)。
- 多人模型包由 [check_spirenet_and_release.py](scripts/check_spirenet_and_release.py) 在本机手动发布，使用 `coop-models-YYYYMMDD-HHmm` tag；上游 SpireNet 与 spire-advisor 版本/提交检查由 [upstream-check.yml](.github/workflows/upstream-check.yml) 每日运行。

每个版本建议包含：
- **面向玩家（Steam 创意工坊公开评论 / ChangeNote）**：通俗易懂的中英双语更新摘要，可直接复制粘贴到创意工坊评论区。
- **开发者变更**：技术改动与验证说明。

## [Unreleased]

## [0.3.1-rc.2] - 2026-12-27

### 面向玩家（Steam 创意工坊评论区 / ChangeNote）

**中文**
- 最推荐的操作（出牌、按钮、地图节点、商品、药水等）加高亮框；推荐丢弃药水时，药水栏图标直接标红提示。
- 修复联机时队友操作期间面板和角标消失：现在照常更新并以灰色显示、提示“队友操作中，别急”，等队友结算完再自动出手。
- 修复联机营火愈合概率在按钮和队友身上重复显示：队友身上的概率只在点击愈合选目标时出现。

**English**
- The top recommended action (card, button, map node, shop item, potion, etc.) is now framed; when discarding a potion is recommended, its icon in the potion bar is marked in red.
- Fixed the panel and tags disappearing while a co-op teammate is acting: they now keep updating, shown greyed with a "teammate is acting" note, and auto-play waits for the teammate to finish.
- Fixed the co-op Mend probability showing both on the button and on teammates: teammates are only tagged while you pick whom to Mend.

### 开发者变更
- 最优锚点统一绘制脉动框（按控件旋转贴合）；`SpireUiAnchors` 在丢弃为最优且药水弹窗未打开时把锚点放到药水图标上，卡包选择改用 `NCardBundle.Hitbox`。
- `Scanner` 在仅队友动作/选择导致忙碌时（`OnlyTeammatesBusy`）生成 `ScanResult.Preview` 决策：不含队友动作、不更新防循环/购药等状态、不派发，HUD 灰色显示。

## [0.3.1-rc.1] - 2026-12-26

相关反馈：#2（本版包含满栏换药、商店/事件丢药限制、联机营火治疗队友；取回手牌的推荐尚未改变，内置 v2.2 权重未启用 `draw_top_select_v1`）。

### 面向玩家（Steam 创意工坊评论区 / ChangeNote）

**中文**
- 拿起指向性的牌或使用药水选目标时，在敌人和联机队友身上显示推荐概率，并高亮最推荐的目标。
- 修复药水栏已满且战后奖励有新药水时无法推荐丢弃旧药水换新药水的问题，并在丢药时估算完整换药（丢旧得新）的胜率变化。
- 完善商店、事件与奖励界面的无意义丢药过滤：未满栏、商店无买得起的药水、事件不提供药水或已结束、或持有无法获取药水的遗物时不再推荐丢弃药水，并避免在商店买药后立刻丢弃刚买的药水；同时保留腰带扣、精致蕨叶、石化蟾蜍和混沌药水等合理丢药例外。
- 联机营火现在支持推荐并执行治疗队友（Mend），并标注具体目标队友。
- 补齐毒杀安全直结回合、提琴×赌博筹码 0 弃牌保护、多莉之镜禁复制诅咒，以及奖励页捡遗物后对已跳过选牌的静默预判（仍跳过时不再反复重开界面）。

**English**
- When you pick up a targeted card or aim a potion, each enemy or co-op teammate now shows the recommended probability, with the best target highlighted.
- Fixed full-belt potion swapping on reward screens so the AI can recommend discarding an old potion to pick up a new reward potion, with full swap (discard + acquire) win rate change forecasts.
- Tightened pointless potion-discard filtering across reward, shop, and event screens (requires a full belt and an obtainable/affordable potion, prevents discarding potions bought during the same shop visit, and preserves Belt Buckle, Delicate Frond, Petrified Toad, and Entropic Brew exemptions).
- Co-op rest sites now support recommending and executing Mend (healing a teammate) with explicit target selection.
- Added safe guaranteed poison-lethal instant EndTurn, Fiddle × Gambling Chip 0-discard safeguard, Dolly's Mirror anti-Curse copy ban, and post-relic 1-step pre-inference for skipped card rewards (keeps skipped screens closed when the model still skips).

### 开发者变更
- `SpireUiAnchors` 新增 `CollectTargeted` / `HeldModel` / `ForTargets`：按 `HoveredModelTracker` 识别手持卡牌与选目标中的药水，在目标生物 `Hitbox` 上渲染概率角标与目标框。
- 新增 `Sts2Rl.Inference/PotionDiscardGuard.cs`（含 `ShopPotionPurchaseTracker`），对齐上游 SpireAdvisor v1.9.0 `ux_guard.py` / `cycle.py` 的全场景丢药过滤，并在 `PlayerAiMod.SpireNet.cs` 中直接检查 `RewardContext.Set.Rewards`、`ShopContext.Inventory.AllEntries` 与 `EventContext.Options`；`DeckWhatIf.cs` 满栏丢药在奖励/商店界面改为估算“丢旧得新”整体换药变化。
- `RoomDecisions.Rest` 放开 `MendRestSiteOption` 并按上游训练协议为每位队友生成独立动作（`aux = targetSeat`）；同步补齐 `Labels.cs` 目标队友文案、`SpireUiAnchors.cs` 队友角色角标、`Scanner.cs` 选目标期间等待与 `Assist.Rest` 经 `NTargetManager` 自动选择目标队友。
- 为 `export_spirenet.py` 与纯 .NET 9 推理引擎（`SpireNetModel.V22DrawTopSelect.cs`）完整移植上游 `draw_top_select_v1` 模块，更新 `schemas/spirenet/upstream_release.json`，并在 `test_spirenet_parity.py` 验证与 PyTorch fp32 数值强一致（误差 `< 5e-5`）。
- 大幅降低与上游 `third_party/spire-advisor` 的重复维护成本并建立防漏同步体系：`Sts2Rl.SpireObs.csproj` 直接链接编译 `third_party/spire-advisor/mod/` 中 29 个未改动文件，并通过纯 .NET 9 MSBuild 目标（`UpstreamPatch.targets` + `upstream_patches.xml`）在编译期对 11 个仅需微小 PE/WhatIf/联机改动的上游文件（含全部 `HostSrc` 与 `Game/Assist.cs`）应用精确锚点补丁，净删 ~5,500 行本地上游副本，仅保留 5 个深度联机/多语言/内存加载覆写；新增 `schemas/spirenet/spire_advisor_sync.json` 与 `scripts/sync_spire_advisor.py`（支持 `--check`/`--diff`/`--update`/`--ack`），配合 `python/sts2_rl/codegen_ux_guard.py`、`python/tests/test_ux_guard_sync.py` 与每日运行的 `upstream-check.yml`（同时监控 `YuuLuo/spirenet` 与 `YuuLuo/spire-advisor` Release 和 `main` 提交），确保上游新增 `HostSrc`、锚点变化、`PinnedVersion`、`UxGuardTables.g.cs` 或剩余覆写基线发生任何变动时均被及时发现。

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
