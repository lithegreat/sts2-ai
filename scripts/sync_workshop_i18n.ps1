param(
    [string]$ItemId = "",
    [string]$ModIdFile = "",
    [string]$I18nDir = "",
    [string]$Languages = "",
    [string]$ChangeNote = "",
    [uint32]$AppId = 2868840,
    [ValidateSet("Debug", "Release")]
    [string]$Configuration = "Release",
    [switch]$DryRun,
    [switch]$SkipBuild
)

$ErrorActionPreference = "Stop"
$RepoRoot = Resolve-Path (Join-Path $PSScriptRoot "..")
$Proj = Join-Path $RepoRoot "src\Sts2Rl.WorkshopI18n\Sts2Rl.WorkshopI18n.csproj"
if ([string]::IsNullOrWhiteSpace($I18nDir)) {
    $I18nDir = Join-Path $RepoRoot "src\Sts2Rl.PlayerMod\workshop\i18n"
}
if ([string]::IsNullOrWhiteSpace($ModIdFile)) {
    $ModIdFile = Join-Path $RepoRoot "dist\Sts2AiAutoPlay_Workshop\mod_id.txt"
}

if (-not $SkipBuild) {
    $env:DOTNET_NOLOGO = "1"
    $env:DOTNET_CLI_TELEMETRY_OPTOUT = "1"
    Write-Host "[1/2] Building Sts2Rl.WorkshopI18n ($Configuration)..." -ForegroundColor Cyan
    dotnet build $Proj -c $Configuration
    if ($LASTEXITCODE -ne 0) { throw "dotnet build failed for Sts2Rl.WorkshopI18n" }
}

$Exe = Join-Path $RepoRoot "src\Sts2Rl.WorkshopI18n\bin\$Configuration\net9.0\Sts2Rl.WorkshopI18n.exe"
if (-not (Test-Path $Exe)) {
    throw "Built executable not found: $Exe"
}

$ToolArgs = @("--i18n-dir", $I18nDir, "--mod-id-file", $ModIdFile, "--app-id", "$AppId")
if (-not [string]::IsNullOrWhiteSpace($ItemId)) { $ToolArgs += @("--item-id", $ItemId) }
if (-not [string]::IsNullOrWhiteSpace($Languages)) { $ToolArgs += @("--languages", $Languages) }
if (-not [string]::IsNullOrWhiteSpace($ChangeNote)) { $ToolArgs += @("--change-note", $ChangeNote) }
if ($DryRun) { $ToolArgs += "--dry-run" }

Write-Host "[2/2] Running Sts2Rl.WorkshopI18n..." -ForegroundColor Cyan
& $Exe @ToolArgs
if ($LASTEXITCODE -ne 0) { throw "Workshop i18n sync failed (exit $LASTEXITCODE)" }
