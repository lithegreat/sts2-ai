# 打包与发布指南

发布脚本是跨平台 Python，在仓库根目录运行，Windows 与 WSL2 命令相同。需要 .NET SDK（见 `global.json`）、项目 `.venv`（导出模型用，脚本会自动找到；用 `uv sync` 创建）、本地合作模型库（见下节）、子模块 `third_party/spirenet` 及其 SpireHost 构建生成的 `host/vocab/catalog.json`、`runtime/game` 中的游戏程序集；推送 GitHub 需要 `git` 与 `gh`。

## 合作模型从哪里来

训练在独立仓库 [sts2-ai-research](https://github.com/lithegreat/sts2-ai-research) 进行。过盲评门槛的新最佳模型会自动存进它的 `models/`（不受 Git 跟踪，请另做备份）。本仓库默认从并列目录 `../sts2-ai-research/models` 读取，可用环境变量 `STS2_MODEL_STORE` 指定其他位置。

[coop_models.lock.json](../schemas/spirenet/coop_models.lock.json) 记录随包发布的模型（名称、SHA-256、盲测成绩）。打包只认它：库中缺少对应条目或哈希不符时直接报错。只有 `release.py` 改它：

- 默认取库中最新模型；与 lock 不同时列出新旧成绩，输入 `y` 才换。
- `--model <名称>`（可重复，分别指定 COOP / COOP_2P）指定或回滚到某个条目；`--keep-model` 沿用 lock。
- 换模型时先写 lock 并运行 `test_spirenet_locked_coop_parity`，失败则还原并停止。
- 工坊描述各语言的标题胜率须与 lock 中模型一致，`site/docs/` 胜率页须与工坊描述一致，否则打 tag 前停止。
- 恢复已打 tag 的发版时只用该提交的 lock。
- 合作模型与合作胜率头均不入本仓库；单人专精权重仍取自 `.tools/spirenet-weights/`。

## 版本号

[Sts2AiAutoPlay.json](../src/Sts2Rl.PlayerMod/Sts2AiAutoPlay.json) 的 `version` 是唯一版本来源，Git tag `vX.Y.Z` 与它一致，由 `release.py` 修改和创建，不手工改。按 [SemVer](https://semver.org/)：PATCH 为修复与性能优化；MINOR 为新功能、模型明显升级或提高最低游戏版本。已发布的 tag 不移动、不覆盖，出问题就发更高的版本号。

## 是否需要发版

```bash
python scripts/check_release_needed.py [--teammate-repo <路径>]
```

只读脚本，对比两个仓库各自最新的正式版 tag（含未提交改动），分别给出“需要发版 / 只需更新创意工坊页面 / 需要人工确认 / 不需要发版”。CI 会把结果写入运行摘要，不会自动发版。

- 按文件路径判断，偏保守：只改注释也会报“需要发版”。新增打包输入时须同步脚本里的路径清单。
- 队友 Mod 不打包核心库，所以另外检查核心库中删除或改写的 `public` 声明；接口成员等不带 `public` 关键字的改动查不出来。
- 查不出未入库的单人权重（`.tools/`）变化和游戏更新导致的补丁失效。

## 速查总览

| 目标 | 命令 | 改版本 / 打 Tag | 推送 GitHub / Release | 上传创意工坊 |
|---|---|---|---|---|
| **只本地打包** | `python scripts/package_player_mod.py` | 否 | 否 | 否 |
| **发预览版（默认只发 GitHub）** | `python scripts/release.py --version X.Y.Z-rc.N --change-note "..." --push` | 是 | 是 | 否 |
| **只上传 GitHub** | `python scripts/release.py --version X.Y.Z --change-note "..." --push --no-workshop --no-i18n` | 是 | 是 | 否 |
| **一键上传创意工坊（含 10 国文案）** | `python scripts/release.py --workshop-only` | 否 | 否 | 是 |
| **只更新工坊文案** | `python scripts/sync_workshop_i18n.py` | 否 | 否 | 仅标题与描述 |
| **一键全量发布** | `python scripts/release.py --version X.Y.Z --change-note "..." --push` | 是 | 是 | 是 |

---

## 1. 只本地打包

```bash
# 编译 Release、导出 6 个单人 + 多人 (.snm)、生成安装包与 Workshop 工作区，并运行 PE 规则 1–5 自检
python scripts/package_player_mod.py

# 可选：指定权重目录或合作检查点（合作模型默认按 coop_models.lock.json 从模型库读取）
python scripts/package_player_mod.py --spirenet-dir .tools/spirenet-weights/v2.2 --coop-checkpoint <path/to/best_coop_4p_a10.pt>

# 可选：带诊断日志的调试构建（写入 godot.log）；release.py 也接受 --debug，正式发布不要加
python scripts/package_player_mod.py --debug
```

输出产物：
- 本地一键安装目录：`dist/Sts2AiAutoPlay/`（在 Windows 上双击 `Install_Sts2AiAutoPlay.bat` 安装到游戏目录）
- Steam 创意工坊工作区：`dist/Sts2AiAutoPlay_Workshop/`

---

## 2. 发布新版本

发版前：

1. 在 `CHANGELOG.md` 写好 `## [X.Y.Z]` 小节（正式版须有面向玩家的中文和 English 说明）；更新工坊描述的“最近更新”与 `workshop/i18n/metadata.json` 各语言的 `changeNote`。
2. 运行 `python scripts/sync_docs_site.py`，把生成的 `site/docs/changelog*.md` 一起提交。
3. 若本版本改动了 `third_party/sts2-ai-core` 或 HUD 扩展接口，先推送 `sts2-ai-core` 并同步升级两仓子模块，运行 `python scripts/check_teammate_compat.py --strict-submodule --build` 确认与 `Sts2AiTeammate` 双仓联合编译及双份 PE 审计全部通过（详见 [CROSS_MOD_COMPAT.md](../third_party/sts2-ai-core/docs/CROSS_MOD_COMPAT.md)）。
4. 推送 `main`，等 CI 通过。
5. 建议先 `python scripts/package_player_mod.py` 进游戏实测，正式版之前先发一个 `-rc.N`。

```bash
# 预览（不改文件、不推送、不上传；未通过的检查以 [DRY-RUN] Would stop 列出）
python scripts/release.py --version 0.2.0 --push --dry-run

# 全量发布：检查、确认并校验模型、打包、Tag 与推送、上传 ZIP、上传创意工坊、同步 10 国语言文案
python scripts/release.py --version 0.2.0 --change-note "中文摘要 / English summary" --push
```

`release.py` 按以下顺序执行，任一步失败即停止：

1. **检查**：工作区干净；`CHANGELOG.md` 有该版本小节；玩家文档站与 CHANGELOG 同步；当前分支是 `main`、与 `origin/main` 一致，且该提交的 CI 已通过。
2. **选择模型**：按上文规则确认要发布的合作模型，并检查文档胜率。
3. **校验与打包**：换了模型时写 lock 并跑 parity，然后打包并通过 PE 自检。失败时还原版本号与 lock 改动，不产生 tag。
4. **提交版本号与 lock、打 tag、推送、上传**。

打 tag 之后失败（如上传中断）时，停在同一提交上用相同版本号重跑即可续发；tag 指向其他提交时脚本会拒绝，需换新版本号。

常用参数（见 [release.py](../scripts/release.py)）：
- `--no-package-upload` / `--no-workshop` / `--no-i18n`：跳过对应步骤。
- `--mod-uploader <path>`：默认查找 PATH、`.tools/sts2-mod-uploader/`、`.tools/`、`runtime/tools/`。
- `--allow-dirty`：允许工作区有未提交改动。
- `--skip-git-checks`：跳过分支、`origin/main` 与 CI 检查（仅应急；CHANGELOG 与文档站检查不可跳过）。
- **预发布版号（`0.2.0-rc.1`）默认只发 GitHub**：不上传工坊、不同步文案、不改 `workshop.json`。创意工坊只有一个条目，上传预发布版会把它改为 `friends_only`；确需如此时显式加 `--workshop` / `--i18n`。
- 正式版号（`0.2.0`）默认全量发布，工坊可见性为 `public`。

带 `--push` 时，脚本会等待 [release.yml](../.github/workflows/release.yml) 建好 GitHub Release（最多 10 分钟）再上传 ZIP。补传 ZIP：

```bash
gh release upload v0.2.0 dist/Sts2AiAutoPlay-v0.2.0.zip --clobber
```

> 由于 `sts2.dll`、`GodotSharp.dll` 与本地模型权重不提交到 Git，GitHub Actions 只做测试、版本校验与发布说明；完整安装 ZIP 由本地脚本上传。

**玩家说明书网页只随正式版更新**：[pages.yml](../.github/workflows/pages.yml) 在正式版 Tag 的 `release.yml` 成功后部署该 Tag 的内容；推送到 `main` 和预发布版都不会改动线上网页。发版间隙需要修补文档时手动部署，`ref` 填要发布的 Tag 或完整 40 位提交 SHA（短 SHA 会检出失败；留空即当前 `main`，会带上尚未发版的内容）：

```bash
gh workflow run pages.yml -f ref=<tag 或提交>
```

---

## 3. 创意工坊与 WSL

上传需要正在运行并已登录的 **Windows** Steam 客户端：
- Windows：脚本直接调用 `ModUploader.exe`。
- WSL2：脚本把工作区和工具复制到 Windows `%TEMP%` 后调用，再把 `mod_id.txt` / `uploaded_content.txt` 拷回。定位 `%TEMP%` 优先从 `PATH` 查找 `cmd.exe`，缺失时自动扫描挂载的 Windows 盘 `Windows/System32/cmd.exe`，并在 `systemd-binfmt` 清空 `WSLInterop` 时自动经 `/init` 调用。
- 纯 Linux：只能打包和发 GitHub Release，需加 `--no-workshop --no-i18n`。

单独同步文案：`python scripts/sync_workshop_i18n.py`，支持 `--dry-run`（任何平台可用）与 `--languages schinese,english`。

WSL 中若 `git push` 无法读取 HTTPS 凭据，先运行一次 `gh auth setup-git`。

---

## 4. 上游 SpireNet / SpireAdvisor 同步检查与多人模型发布

**上游监控**由 GitHub Actions 每日运行（[upstream-check.yml](../.github/workflows/upstream-check.yml)，每日 08:00 UTC，也可在 Actions 页面手动触发），同时检查 `YuuLuo/spirenet` 新 Release 以及 `YuuLuo/spire-advisor` 的新 Release 和 `main` 提交，并自动开去重 Issue。定时任务只用 GitHub Actions，不在本机创建计划任务或 cron。

**同步 `third_party/spire-advisor` 工作流**：

```bash
# 校验全部本地同步不变量（加 --remote 同时对比 GitHub 上游状态）
python scripts/sync_spire_advisor.py --check --remote

# 拉取上游更新、自动重生成 UxGuardTables.g.cs、同步 PinnedVersion 并校验编译期补丁
python scripts/sync_spire_advisor.py --update

# 查看剩余 5 个本地覆写与 ux_guard.py 的上游精确 diff，人工合入后确认基线
python scripts/sync_spire_advisor.py --diff
python scripts/sync_spire_advisor.py --ack
```

**多人模型发布**需要本地权重与游戏程序集，GitHub 托管 runner 上没有，在本机手动运行：

```bash
python scripts/check_spirenet_and_release.py --dry-run
python scripts/check_spirenet_and_release.py
```

有达标的新权重时，用库中最新模型打包并发布 `coop-models-YYYYMMDD-HHmm` Tag，与 Mod 功能版本（`vX.Y.Z`）并行；它不改 lock。
