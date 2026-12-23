param(
    [string]$SpireNetDir = "",
    [string]$SpireNetCheckpoint = "",
    [string]$SpireNetCharacter = "IRONCLAD",
    [string]$CoopCheckpoint = "",
    [string]$Coop2pCheckpoint = "",
    [string]$Dtype = "fp16",
    [string]$OutDir = "",
    [string]$WorkshopDir = "",
    [switch]$SkipCoopModel
)

$ErrorActionPreference = "Stop"
$RepoRoot = Resolve-Path (Join-Path $PSScriptRoot "..")
if ([string]::IsNullOrWhiteSpace($OutDir)) { $OutDir = Join-Path $RepoRoot "dist\Sts2AiAutoPlay" }
if ([string]::IsNullOrWhiteSpace($WorkshopDir)) { $WorkshopDir = Join-Path $RepoRoot "dist\Sts2AiAutoPlay_Workshop" }
$PythonExe = Join-Path $RepoRoot ".venv\Scripts\python.exe"
if (-not (Test-Path $PythonExe)) { $PythonExe = Join-Path $RepoRoot ".venv/bin/python" }
if (-not (Test-Path $PythonExe)) {
    $fallbackPy = "D:\ss_ai\.venv\Scripts\python.exe"
    if (Test-Path $fallbackPy) { $PythonExe = $fallbackPy }
}
$ModProj = Join-Path $RepoRoot "src\Sts2Rl.PlayerMod\Sts2AiAutoPlay.csproj"
$WorkshopTemplateDir = Join-Path $RepoRoot "src\Sts2Rl.PlayerMod\workshop"

Write-Host "[1/5] Building Sts2AiAutoPlay (Release)..." -ForegroundColor Cyan
$env:DOTNET_NOLOGO = "1"
$env:DOTNET_CLI_TELEMETRY_OPTOUT = "1"
dotnet build $ModProj -c Release
if ($LASTEXITCODE -ne 0) { throw "dotnet build failed" }

# Clean non-runtime compiler byproducts and legacy leftovers from local distribution folder.
Get-ChildItem $OutDir -Filter "*.pdb" -ErrorAction SilentlyContinue | Remove-Item -Force
Get-ChildItem $OutDir -Filter "*.deps.json" -ErrorAction SilentlyContinue | Remove-Item -Force
foreach ($legacyFile in @("model.s2m", "Sts2Rl.Contracts.dll", "Sts2Rl.GameCore.dll", "data\vocab_v1.json")) {
    $legacyPath = Join-Path $OutDir $legacyFile
    if (Test-Path $legacyPath) { Remove-Item $legacyPath -Force }
}

Write-Host "[2/5] Exporting SpireNet .snm models ($Dtype)..." -ForegroundColor Cyan
$env:PYTHONPATH = Join-Path $RepoRoot "python"

# Export SpireNet .snm models (clean models/ first so no stale leftovers ship):
# 1) Explicit single checkpoint (-SpireNetCheckpoint)
# 2) Directory of per-character v2.2 checkpoints (-SpireNetDir, defaulting to .tools\spirenet-weights\v2.2, falling back to v2.1)
# 3) Fallback to single v2.0 ironclad-4m-ema.pt if v2.2/v2.1 dirs are absent.
$modelsOutDir = Join-Path $OutDir "models"
if (Test-Path $modelsOutDir) {
    Get-ChildItem $modelsOutDir -File -ErrorAction SilentlyContinue | Remove-Item -Force
}
if (-not [string]::IsNullOrWhiteSpace($SpireNetCheckpoint) -and (Test-Path $SpireNetCheckpoint)) {
    New-Item -ItemType Directory -Path $modelsOutDir -Force | Out-Null
    $snmOut = Join-Path $modelsOutDir "$($SpireNetCharacter.ToUpperInvariant()).snm"
    & $PythonExe -m sts2_rl.export_spirenet --checkpoint $SpireNetCheckpoint --output $snmOut --dtype $Dtype --character $SpireNetCharacter
    if ($LASTEXITCODE -ne 0) { throw "SpireNet .snm export failed" }
} else {
    if ([string]::IsNullOrWhiteSpace($SpireNetDir)) {
        $v22Dir = Join-Path $RepoRoot ".tools\spirenet-weights\v2.2"
        $v21Dir = Join-Path $RepoRoot ".tools\spirenet-weights\v2.1"
        if (Test-Path $v22Dir) { $SpireNetDir = $v22Dir }
        elseif (Test-Path $v21Dir) { $SpireNetDir = $v21Dir }
    }
    if (-not [string]::IsNullOrWhiteSpace($SpireNetDir) -and (Test-Path $SpireNetDir)) {
        New-Item -ItemType Directory -Path $modelsOutDir -Force | Out-Null
        $roleList = @("IRONCLAD", "SILENT", "DEFECT", "REGENT", "NECROBINDER", "FOOL")
        foreach ($role in $roleList) {
            $ckpt = Get-ChildItem $SpireNetDir -Filter "*.pt" -ErrorAction SilentlyContinue |
                Where-Object { $_.BaseName.ToUpperInvariant().Contains($role) } |
                Sort-Object LastWriteTime -Descending |
                Select-Object -First 1
            if ($null -ne $ckpt) {
                $snmOut = Join-Path $modelsOutDir "$role.snm"
                & $PythonExe -m sts2_rl.export_spirenet --checkpoint $ckpt.FullName --output $snmOut --dtype $Dtype --character $role
                if ($LASTEXITCODE -ne 0) { throw "SpireNet .snm export failed for $role ($($ckpt.Name))" }
            }
        }
    } else {
        $defaultSnmCkpt = Join-Path $RepoRoot ".tools\spirenet-weights\ironclad-4m-ema.pt"
        if (Test-Path $defaultSnmCkpt) {
            New-Item -ItemType Directory -Path $modelsOutDir -Force | Out-Null
            $snmOut = Join-Path $modelsOutDir "IRONCLAD.snm"
            & $PythonExe -m sts2_rl.export_spirenet --checkpoint $defaultSnmCkpt --output $snmOut --dtype $Dtype --character IRONCLAD
            if ($LASTEXITCODE -ne 0) { throw "SpireNet .snm export failed" }
        }
    }
}

# Export trained Multiplayer Co-op models (COOP.snm for 3P/4P and COOP_2P.snm for 2P) so multiplayer
# automatically routes to dedicated RL fine-tuned models while singleplayer keeps the 6 v2.1 specialists.
# Without an explicit -CoopCheckpoint / -Coop2pCheckpoint, sts2_rl.coop_gate picks the best blind-evaluated ones.
if (-not $SkipCoopModel) {
    $RunRoot = Join-Path $RepoRoot "artifacts\runs"
    if (-not (Test-Path $RunRoot)) { $RunRoot = "D:\ss_ai\artifacts\runs" }
    if ([string]::IsNullOrWhiteSpace($CoopCheckpoint) -or [string]::IsNullOrWhiteSpace($Coop2pCheckpoint)) {
        $gateJson = & $PythonExe -m sts2_rl.coop_gate --run-root $RunRoot
        if ($LASTEXITCODE -ne 0) { throw "sts2_rl.coop_gate failed" }
        $gate = $gateJson | ConvertFrom-Json
        foreach ($note in $gate.notes) { Write-Host "  [WARN] $note" -ForegroundColor Yellow }
        if ([string]::IsNullOrWhiteSpace($CoopCheckpoint) -and $gate.coop) { $CoopCheckpoint = $gate.coop.checkpoint }
        if ([string]::IsNullOrWhiteSpace($Coop2pCheckpoint) -and $gate.coop_2p) { $Coop2pCheckpoint = $gate.coop_2p.checkpoint }
    }

    if (-not [string]::IsNullOrWhiteSpace($CoopCheckpoint) -and (Test-Path $CoopCheckpoint)) {
        New-Item -ItemType Directory -Path $modelsOutDir -Force | Out-Null
        $coopSnmOut = Join-Path $modelsOutDir "COOP.snm"
        Write-Host "  Exporting Multiplayer Co-op model -> COOP.snm ($CoopCheckpoint)..." -ForegroundColor Green
        & $PythonExe -m sts2_rl.export_spirenet --checkpoint $CoopCheckpoint --output $coopSnmOut --dtype $Dtype --character COOP
        if ($LASTEXITCODE -ne 0) { throw "SpireNet COOP.snm export failed ($CoopCheckpoint)" }
    } else {
        Write-Host "  [WARN] No CoopCheckpoint found; multiplayer will fall back to per-character specialist .snm models." -ForegroundColor Yellow
    }

    if (-not [string]::IsNullOrWhiteSpace($Coop2pCheckpoint) -and (Test-Path $Coop2pCheckpoint)) {
        New-Item -ItemType Directory -Path $modelsOutDir -Force | Out-Null
        $coop2pSnmOut = Join-Path $modelsOutDir "COOP_2P.snm"
        Write-Host "  Exporting Dedicated 2P Co-op model -> COOP_2P.snm ($Coop2pCheckpoint)..." -ForegroundColor Green
        & $PythonExe -m sts2_rl.export_spirenet --checkpoint $Coop2pCheckpoint --output $coop2pSnmOut --dtype $Dtype --character COOP_2P
        if ($LASTEXITCODE -ne 0) { throw "SpireNet COOP_2P.snm export failed ($Coop2pCheckpoint)" }
    }
}

Write-Host "[3/5] Generating local one-click installer & README..." -ForegroundColor Cyan
$InstallBat = @'
@echo off
setlocal
title Install STS2 Deep RL Auto-Play & AI Advisor Mod

set "MOD_SRC=%~dp0"
set "GAME_DIR="

for %%P in (
    "C:\Program Files (x86)\Steam\steamapps\common\Slay the Spire 2"
    "D:\SteamLibrary\steamapps\common\Slay the Spire 2"
    "E:\SteamLibrary\steamapps\common\Slay the Spire 2"
    "F:\SteamLibrary\steamapps\common\Slay the Spire 2"
) do (
    if exist "%%~P\SlayTheSpire2.exe" (
        set "GAME_DIR=%%~P"
        goto :found
    )
)

echo Could not auto-detect Slay the Spire 2 folder.
set /p "GAME_DIR=Please paste your Slay the Spire 2 install path (containing SlayTheSpire2.exe): "

:found
if not exist "%GAME_DIR%\SlayTheSpire2.exe" (
    echo [ERROR] SlayTheSpire2.exe not found in: "%GAME_DIR%"
    pause
    exit /b 1
)

set "DEST=%GAME_DIR%\mods\Sts2AiAutoPlay"
if not exist "%GAME_DIR%\mods" mkdir "%GAME_DIR%\mods"
if not exist "%DEST%" mkdir "%DEST%"

echo Installing Sts2AiAutoPlay into "%DEST%" ...
if not exist "%DEST%\data" mkdir "%DEST%\data"
if not exist "%DEST%\data\spirenet" mkdir "%DEST%\data\spirenet"
copy /Y "%MOD_SRC%Sts2AiAutoPlay.dll" "%DEST%\" >nul
copy /Y "%MOD_SRC%Sts2AiAutoPlay.json" "%DEST%\" >nul
copy /Y "%MOD_SRC%Sts2Rl.Inference.dll" "%DEST%\" >nul
copy /Y "%MOD_SRC%Sts2Rl.SpireObs.dll" "%DEST%\" >nul
if exist "%MOD_SRC%THIRD_PARTY_NOTICES.md" copy /Y "%MOD_SRC%THIRD_PARTY_NOTICES.md" "%DEST%\" >nul
if exist "%MOD_SRC%LICENSE" copy /Y "%MOD_SRC%LICENSE" "%DEST%\" >nul
if exist "%MOD_SRC%data\spirenet\vocab.json" copy /Y "%MOD_SRC%data\spirenet\vocab.json" "%DEST%\data\spirenet\" >nul
if exist "%MOD_SRC%data\spirenet\fair-localization-eng.json" copy /Y "%MOD_SRC%data\spirenet\fair-localization-eng.json" "%DEST%\data\spirenet\" >nul
if exist "%MOD_SRC%models\*.snm" (
    if not exist "%DEST%\models" mkdir "%DEST%\models"
    copy /Y "%MOD_SRC%models\*.snm" "%DEST%\models\" >nul
)

echo.
echo [SUCCESS] Installed! Launch Slay the Spire 2 and enable Mods in Settings.
echo Hotkeys in-game:
echo   F7  = Step Once (execute 1 best AI action immediately)
echo   F8  = Cycle Mode (OFF / ADVISOR / AUTO COMBAT / AUTO FULL RUN)
echo   F9  = Cycle Auto-Play Speed (0.10s / 0.25s / 0.45s / 0.80s / 1.50s / 2.50s)
echo   F10 = Collapse / Expand AI HUD Panel
echo Built-in models: 6 solo SpireNet specialists (models\<CHARACTER>.snm) + co-op (models\COOP.snm / COOP_2P.snm).
echo.
pause
'@
Set-Content -Path (Join-Path $OutDir "Install_Sts2AiAutoPlay.bat") -Value $InstallBat -Encoding ASCII

$Readme = @'
STS2 Deep RL Auto-Play & AI Advisor Mod (Sts2AiAutoPlay)
=======================================================

Features:
- Zero external dependencies (no Python, PyTorch, CUDA, or native C++ DLLs required).
- Pure .NET 9 SIMD neural inference (~10 MB FP16 model, ~13 ms on CPU).
- Full Steam Workshop compliance: pure managed C#, zero native/PInvoke/process calls,
  and all asset/settings I/O routed through MegaCrit's official ModStorage API.
- Supports Singleplayer & Multiplayer Co-op (uses official ActionQueueSynchronizer,
  VoteForMapCoordAction, and MerchantSynchronizer; only controls local player).
- Automatic mode-aware model loading: singleplayer uses dedicated per-character v2.2 specialist
  models (models\<CHARACTER>.snm); multiplayer co-op automatically switches to the RL fine-tuned
  co-op models when bundled (models\COOP_2P.snm for 2P, models\COOP.snm otherwise).
- Built-in player-side UXGuard (prevents pointless potion discards, prioritizes free
  gold/relic rewards, bans detected non-combat loops), duplicate-action suppression,
  and auto-pause after 5 consecutive execution failures.
- Modern draggable HUD overlay: drag header to reposition (persisted via official
  ModStorage), double-click header to reset, segmented mode switcher, clickable Top-5
  recommendations with probability bars, KPI cards (Win% / Value / Est.HP / +Floors),
  opacity cycle, and floating badge toggle.
- Hotkeys:
  - F7  : Step Once (execute 1 best AI action immediately).
  - F8  : Cycle Mode (OFF / ADVISOR / AUTO COMBAT / AUTO FULL RUN).
  - F9  : Cycle Auto-Play Speed (0.10s / 0.25s / 0.45s / 0.80s / 1.50s / 2.50s).
  - F10 : Collapse / Expand AI HUD Panel.

One-Click Installation:
  Run Install_Sts2AiAutoPlay.bat (or copy this folder into <Slay the Spire 2>\mods\Sts2AiAutoPlay\).

Project GitHub:
  https://github.com/lithegreat/sts2-ai

License:
  GPL-3.0-or-later, no warranty. See LICENSE; source code is at the GitHub address above.

Credits & Open-Source Attribution:
  Built-in 6-character specialist AI weights (v2.2 19M) and fair-play observation encoding are
  derived from SpireNet (https://github.com/YuuLuo/spirenet) and spire-advisor
  (https://github.com/YuuLuo/spire-advisor) by YuuLuo, used under the MIT License.
  See THIRD_PARTY_NOTICES.md for the full license text.
'@
Set-Content -Path (Join-Path $OutDir "README.txt") -Value $Readme -Encoding UTF8

Write-Host "[4/5] Building clean Steam Workshop workspace ($WorkshopDir)..." -ForegroundColor Cyan
New-Item -ItemType Directory -Path $WorkshopDir -Force | Out-Null
# Preserve existing mod_id.txt / uploaded_content.txt at workspace root, rebuild content/ cleanly.
$ContentDir = Join-Path $WorkshopDir "content"
if (Test-Path $ContentDir) {
    Remove-Item $ContentDir -Recurse -Force
}
New-Item -ItemType Directory -Path (Join-Path $ContentDir "data\spirenet") -Force | Out-Null

$CoreFiles = @(
    "Sts2AiAutoPlay.json",
    "Sts2AiAutoPlay.dll",
    "Sts2Rl.Inference.dll",
    "Sts2Rl.SpireObs.dll",
    "THIRD_PARTY_NOTICES.md",
    "LICENSE"
)
foreach ($file in $CoreFiles) {
    $src = Join-Path $OutDir $file
    if (-not (Test-Path $src)) { throw "Missing required mod artifact: $src" }
    Copy-Item $src (Join-Path $ContentDir $file) -Force
}
Copy-Item (Join-Path $OutDir "data\spirenet\vocab.json") (Join-Path $ContentDir "data\spirenet\vocab.json") -Force
Copy-Item (Join-Path $OutDir "data\spirenet\fair-localization-eng.json") (Join-Path $ContentDir "data\spirenet\fair-localization-eng.json") -Force

$ModelsSrc = Join-Path $OutDir "models"
if (Test-Path $ModelsSrc) {
    $modelFiles = Get-ChildItem $ModelsSrc -File -ErrorAction SilentlyContinue | Where-Object { $_.Extension -eq ".snm" }
    if ($modelFiles.Count -gt 0) {
        $modelsDst = Join-Path $ContentDir "models"
        New-Item -ItemType Directory -Path $modelsDst -Force | Out-Null
        foreach ($mf in $modelFiles) {
            Copy-Item $mf.FullName (Join-Path $modelsDst $mf.Name) -Force
        }
    }
}

foreach ($tpl in @("workshop.json", "description.txt", "image.png")) {
    $src = Join-Path $WorkshopTemplateDir $tpl
    if (-not (Test-Path $src)) { throw "Missing Workshop template asset: $src" }
    $dst = Join-Path $WorkshopDir $tpl
    # Keep user-customized workshop.json if already present, otherwise copy template.
    if ($tpl -eq "workshop.json" -and (Test-Path $dst)) { continue }
    Copy-Item $src $dst -Force
}

Write-Host "[5/5] Running Steam Workshop rules self-audit..." -ForegroundColor Cyan
# Rule check A: image.png exists and < 1 MB
$imgInfo = Get-Item (Join-Path $WorkshopDir "image.png")
if ($imgInfo.Length -ge 1MB) {
    throw "Workshop image.png must be < 1 MB (actual: $($imgInfo.Length) bytes)"
}

# Rule check B: no forbidden scripts / native binaries / debug files inside content/
$forbiddenExts = @(".bat", ".cmd", ".exe", ".ps1", ".py", ".sh", ".so", ".dylib", ".pdb")
$contentFiles = Get-ChildItem $ContentDir -Recurse -File
foreach ($cf in $contentFiles) {
    if ($forbiddenExts -contains $cf.Extension.ToLowerInvariant() -or $cf.Name.EndsWith(".deps.json", [System.StringComparison]::OrdinalIgnoreCase)) {
        throw "Forbidden file inside Workshop content/: $($cf.FullName)"
    }
}

# Rule check C: manifest JSON & extra_dlls completeness
$manifestJson = Get-Content (Join-Path $ContentDir "Sts2AiAutoPlay.json") -Raw | ConvertFrom-Json
foreach ($extraDll in $manifestJson.extra_dlls) {
    if (-not (Test-Path (Join-Path $ContentDir $extraDll))) {
        throw "Manifest extra_dll missing in content/: $extraDll"
    }
}

# Rule check D: PE metadata audit on every shipped DLL (Rules 1-5)
$bannedTypePrefixes = @(
    "System.IO.File",
    "System.IO.Directory",
    "System.IO.Path",
    "System.Diagnostics.Process",
    "System.Runtime.InteropServices.DllImport",
    "System.Runtime.InteropServices.NativeLibrary",
    "System.Reflection.Emit",
    "System.Security.Cryptography",
    "System.Net.",
    "System.Runtime.Loader"
)
foreach ($dllFile in (Get-ChildItem $ContentDir -Filter "*.dll")) {
    $fs = [System.IO.File]::OpenRead($dllFile.FullName)
    $pe = New-Object System.Reflection.PortableExecutable.PEReader($fs)
    try {
        if (-not $pe.HasMetadata) {
            throw "Native (non-.NET) DLL rejected by Workshop Rule 1: $($dllFile.Name)"
        }
        $mr = [System.Reflection.Metadata.PEReaderExtensions]::GetMetadataReader($pe)
        foreach ($mh in $mr.MethodDefinitions) {
            $md = $mr.GetMethodDefinition($mh)
            if (($md.Attributes -band [System.Reflection.MethodAttributes]::PinvokeImpl) -ne 0) {
                throw "P/Invoke method rejected by Workshop Rule 1 in $($dllFile.Name): $($mr.GetString($md.Name))"
            }
        }
        foreach ($th in $mr.TypeReferences) {
            $tr = $mr.GetTypeReference($th)
            $ns = $mr.GetString($tr.Namespace)
            $nm = $mr.GetString($tr.Name)
            $full = if ($ns) { "$ns.$nm" } else { $nm }
            foreach ($bp in $bannedTypePrefixes) {
                if ($full.StartsWith($bp, [System.StringComparison]::Ordinal)) {
                    throw "Disallowed API TypeRef '$full' found in $($dllFile.Name)"
                }
            }
        }
        foreach ($mrh in $mr.MemberReferences) {
            $mref = $mr.GetMemberReference($mrh)
            if ($mref.Parent.Kind -eq [System.Reflection.Metadata.HandleKind]::TypeReference) {
                $ptr = $mr.GetTypeReference([System.Reflection.Metadata.TypeReferenceHandle]$mref.Parent)
                $pfull = "$($mr.GetString($ptr.Namespace)).$($mr.GetString($ptr.Name))"
                $mname = $mr.GetString($mref.Name)
                if ($pfull -eq "System.Reflection.Assembly" -and $mname.StartsWith("Load", [System.StringComparison]::Ordinal)) {
                    throw "Runtime Assembly.Load* rejected by Workshop Rule 3 in $($dllFile.Name)"
                }
                if ($pfull -eq "System.Environment" -and $mname -ne "get_CurrentManagedThreadId") {
                    throw "Disallowed System.Environment.$mname call in $($dllFile.Name)"
                }
            }
        }
    } finally {
        $pe.Dispose()
        $fs.Dispose()
    }
}

Write-Host "Workshop compliance self-audit PASSED (0 native DLLs, 0 P/Invokes, 0 banned TypeRefs)." -ForegroundColor Green
Write-Host "`nLocal installer folder: $OutDir" -ForegroundColor Cyan
Get-ChildItem $OutDir | Format-Table Name, Length -AutoSize
Write-Host "Steam Workshop workspace: $WorkshopDir" -ForegroundColor Cyan
Get-ChildItem $WorkshopDir -Recurse -File | ForEach-Object {
    [PSCustomObject]@{
        RelativePath = $_.FullName.Substring($WorkshopDir.Length + 1)
        Length = $_.Length
    }
} | Format-Table -AutoSize
Write-Host "Upload command: ModUploader.exe upload -w `"$WorkshopDir`"" -ForegroundColor Green
Write-Host "Sync i18n text: .\scripts\sync_workshop_i18n.ps1" -ForegroundColor Green
Write-Host "Status command: ModUploader.exe status -w `"$WorkshopDir`"" -ForegroundColor Green
