param(
    [string]$CheckpointPath = "",
    [string]$Dtype = "fp16",
    [string]$OutDir = "D:\ss_ai\dist\Sts2AiAutoPlay"
)

$ErrorActionPreference = "Stop"
$RepoRoot = Resolve-Path (Join-Path $PSScriptRoot "..")
$PythonExe = Join-Path $RepoRoot ".venv\Scripts\python.exe"
$ModProj = Join-Path $RepoRoot "src\Sts2Rl.PlayerMod\Sts2AiAutoPlay.csproj"

Write-Host "[1/3] Building Sts2AiAutoPlay (Release)..." -ForegroundColor Cyan
dotnet build $ModProj -c Release
if ($LASTEXITCODE -ne 0) { throw "dotnet build failed" }

Write-Host "[2/3] Exporting model.s2m ($Dtype)..." -ForegroundColor Cyan
$env:PYTHONPATH = Join-Path $RepoRoot "python"
$ModelOut = Join-Path $OutDir "model.s2m"
if ([string]::IsNullOrWhiteSpace($CheckpointPath)) {
    & $PythonExe -m sts2_rl.export_model --dtype $Dtype --output $ModelOut
} else {
    & $PythonExe -m sts2_rl.export_model --checkpoint $CheckpointPath --dtype $Dtype --output $ModelOut
}
if ($LASTEXITCODE -ne 0) { throw "model export failed" }

Write-Host "[3/3] Generating one-click installer & README..." -ForegroundColor Cyan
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
copy /Y "%MOD_SRC%Sts2AiAutoPlay.dll" "%DEST%\" >nul
copy /Y "%MOD_SRC%Sts2AiAutoPlay.json" "%DEST%\" >nul
copy /Y "%MOD_SRC%Sts2Rl.Contracts.dll" "%DEST%\" >nul
copy /Y "%MOD_SRC%Sts2Rl.GameCore.dll" "%DEST%\" >nul
copy /Y "%MOD_SRC%Sts2Rl.Inference.dll" "%DEST%\" >nul
copy /Y "%MOD_SRC%data\vocab_v1.json" "%DEST%\data\" >nul
if exist "%MOD_SRC%model.s2m" copy /Y "%MOD_SRC%model.s2m" "%DEST%\" >nul
if exist "%MOD_SRC%models\*.s2m" (
    if not exist "%DEST%\models" mkdir "%DEST%\models"
    copy /Y "%MOD_SRC%models\*.s2m" "%DEST%\models\" >nul
)

echo.
echo [SUCCESS] Installed! Launch Slay the Spire 2 and enable Mods in Settings.
echo Hotkeys in-game:
echo   F7  = Step Once (execute 1 best AI action immediately)
echo   F8  = Cycle Mode (OFF / ADVISOR / AUTO COMBAT / AUTO FULL RUN)
echo   F9  = Cycle Auto-Play Speed (0.15s / 0.45s / 0.90s)
echo   F10 = Collapse / Expand AI HUD Panel
echo Optional per-character weights: place models\IRONCLAD.s2m, models\SILENT.s2m, etc.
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
- Supports Singleplayer & Multiplayer Co-op (uses official ActionQueueSynchronizer,
  VoteForMapCoordAction, and MerchantSynchronizer; only controls local player).
- Automatic per-character model loading (models\<CHARACTER>.s2m -> fallback model.s2m).
- Built-in player-side UXGuard (prevents pointless potion discards, prioritizes free
  gold/relic rewards, bans detected non-combat loops), duplicate-action suppression,
  and auto-pause after 5 consecutive execution failures.
- Hotkeys:
  - F7  : Step Once (execute 1 best AI action immediately).
  - F8  : Cycle Mode (OFF / ADVISOR / AUTO COMBAT / AUTO FULL RUN).
  - F9  : Cycle Auto-Play Speed (0.15s / 0.45s / 0.90s).
  - F10 : Collapse / Expand AI HUD Panel.

One-Click Installation:
  Run Install_Sts2AiAutoPlay.bat (or copy this folder into <Slay the Spire 2>\mods\Sts2AiAutoPlay\).
'@
Set-Content -Path (Join-Path $OutDir "README.txt") -Value $Readme -Encoding UTF8

Get-ChildItem $OutDir | Format-Table Name, Length -AutoSize
Write-Host "Packaged cleanly to: $OutDir" -ForegroundColor Green
