# 打包与发布指南

本文整理了 `Sts2AiAutoPlay` 在 Windows（PowerShell 7，仓库根目录 `D:\ss_ai`）下**只本地打包**、**只上传 GitHub**、**只上传创意工坊**以及**一键全量发布**对应的命令与常用参数。

## 速查总览

| 目标 | 入口命令 | 改版本 / 打 Tag | 推送 GitHub / Release | 上传创意工坊 |
|---|---|---|---|---|
| **只本地打包** | `.\scripts\package_player_mod.ps1 -Dtype fp16` | 否 | 否 | 否 |
| **只上传 GitHub** | `.\scripts\release.ps1 -Version X.Y.Z -ChangeNote "..." -Push -UploadWorkshop:$false -SyncWorkshopI18n:$false` | 是 | 是 | 否 |
| **只上传创意工坊** | `package_player_mod.ps1` + `ModUploader.exe upload`（可选 `sync_workshop_i18n.ps1`） | 否 | 否 | 是 |
| **一键全量发布** | `.\scripts\release.ps1 -Version X.Y.Z -ChangeNote "..." -Push` | 是 | 是 | 是 |

---

## 1. 只本地打包（不改版本、不推送、不上传）

```powershell
# 编译 Release、导出 6 个单人 + COOP/COOP_2P (.snm)、生成一键安装包与 Workshop 工作区，并运行 PE 规则 1–5 自检
.\scripts\package_player_mod.ps1 -Dtype fp16

# 可选：指定自定义单人 / 多人权重目录或检查点
.\scripts\package_player_mod.ps1 -SpireNetDir .tools\spirenet-weights\v2.2 -CoopCheckpoint <path\to\best_coop_4p_a10.pt> -Dtype fp16
```

输出产物：
- 本地一键安装目录：`dist\Sts2AiAutoPlay\`（双击 `Install_Sts2AiAutoPlay.bat` 安装到游戏目录）
- Steam 创意工坊工作区：`dist\Sts2AiAutoPlay_Workshop\`（已通过规则 1–5 PE 自检）

---

## 2. 只上传 GitHub（发布代码 / Tag + 上传完整 Mod ZIP）

```powershell
# 可选：先预览版本变更与后续动作（不改文件、不推送）
.\scripts\release.ps1 -Version 0.2.0 -DryRun

# 提交版本升级、创建 v* Tag、推送到 GitHub（触发 release.yml），并打包上传 ZIP 到 GitHub Release；跳过创意工坊
.\scripts\release.ps1 -Version 0.2.0 -ChangeNote "中文摘要 / English summary" -Push -UploadWorkshop:$false -SyncWorkshopI18n:$false
```

如果 `v*` Tag 已推送且 GitHub Release 已存在，只想**单独补传或覆盖 ZIP 资产**：

```powershell
gh release upload v0.2.0 "dist\Sts2AiAutoPlay-v0.2.0.zip" --clobber
```

常用参数说明（详见 [release.ps1](../scripts/release.ps1)）：
- `-DryRun`：仅预览要执行的步骤，不修改文件、不提交、不推送、不上传。
- `-AllowDirty`：允许在工作区存在未提交改动时执行（默认会拦截）。
- `-PackageAndUpload:$false`：仅升级版本、打 Tag、推送触发 Release CI，不打包也不上传 ZIP。
- `-Dtype fp16`：传给 `package_player_mod.ps1` 的导出精度。
- 版本号规则：正式版（如 `0.2.0`）会将 `workshop.json` 的 `visibility` 设为 `public`，预发布版（如 `0.2.0-rc.1`）会设为 `friends_only`。

> 说明：由于 `sts2.dll`、`GodotSharp.dll` 与本地模型权重不提交到 Git，GitHub Actions（[ci.yml](../.github/workflows/ci.yml) / [release.yml](../.github/workflows/release.yml)）只负责跑纯 .NET 9 测试、种子域测试、版本校验与发布 Release 说明；完整可安装 ZIP 由本地 `release.ps1` 通过 `gh release upload` 上传。

---

## 3. 只上传创意工坊（不改版本、不推送 GitHub）

```powershell
# 第 1 步：确保 Workshop 工作区为最新构建产物
.\scripts\package_player_mod.ps1 -Dtype fp16

# 第 2 步：上传创意工坊主体包（ModUploader.exe 可放在 PATH 或 .tools\sts2-mod-uploader\ 下）
ModUploader.exe upload -w "dist\Sts2AiAutoPlay_Workshop"

# 可选：查询创意工坊上传状态
ModUploader.exe status -w "dist\Sts2AiAutoPlay_Workshop"

# 第 3 步（文案有改动时）：同步 10 国语言标题与描述
.\scripts\sync_workshop_i18n.ps1
```

`sync_workshop_i18n.ps1` 常用参数：
- `-DryRun`：预览将要同步的内容，不真正调用 Steam API。
- `-Languages schinese,english`：仅同步指定语言。

---

## 4. 一键全量发布（GitHub + 创意工坊 + 10 国语言文案）

```powershell
# 默认同时执行：版本升级、Tag & Push（触发 GitHub Release CI）、打包上传 ZIP、上传创意工坊、同步 10 国语言文案
.\scripts\release.ps1 -Version 0.2.0 -ChangeNote "中文摘要 / English summary" -Push

# 若 ModUploader.exe 不在 PATH 或 .tools\sts2-mod-uploader\ 下，可手动指定路径：
.\scripts\release.ps1 -Version 0.2.0 -ChangeNote "中文摘要 / English summary" -Push -ModUploaderPath <path\to\ModUploader.exe>
```

---

## 5. 在 WSL 中发布

`release.ps1` 面向 Windows。仓库位于 WSL 时按步骤手动执行：

- 打包：用 Linux 版 `pwsh` 运行 `scripts/package_player_mod.ps1 -Dtype fp16`（自动使用 `.venv/bin/python`）。
- 创意工坊：把 `dist/Sts2AiAutoPlay_Workshop` 与 `.tools/sts2-mod-uploader` 复制到 Windows 本地目录后运行 `ModUploader.exe upload`，完成后将 `mod_id.txt` / `uploaded_content.txt` 拷回。
- 多语言文案：`dotnet build src/Sts2Rl.WorkshopI18n -c Release -r win-x64 --self-contained false -o <Windows 本地目录>`，再运行生成的 `.exe --i18n-dir <i18n> --mod-id-file <mod_id.txt> --app-id 2868840`（可先加 `--dry-run`）。
- GitHub：推送 `v*` Tag 后，用 `gh release upload` 上传 ZIP。

---

## 6. 上游 SpireNet 模型检查与每周多人模型发布

```powershell
# 检查上游 YuuLuo/spirenet 新模型与本地达标多人模型（支持 -DryRun 与 -RegisterWeeklyTask）
.\scripts\check_spirenet_and_release.ps1 -DryRun
```

每周多人模型发布使用 `coop-models-YYYYMMDD-HHmm` Tag，与 Mod 功能版本（`vX.Y.Z`）双轨并行。
