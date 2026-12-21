param(
    [switch]$DryRun,
    [switch]$Force,
    [switch]$SkipGitHubRelease,
    [switch]$RegisterWeeklyTask,
    [string]$TaskName = "Sts2Ai-WeeklySpireNetAndCoopRelease",
    [string]$TaskDay = "Sunday",
    [string]$TaskTime = "10:00",
    [string]$MinCoop4pWr = "0.50",
    [string]$MinCoop2pWr = "0.45"
)

$ErrorActionPreference = "Stop"
$RepoRoot = Resolve-Path (Join-Path $PSScriptRoot "..")
$UpstreamFile = Join-Path $RepoRoot "schemas\spirenet\upstream_release.json"
$StateFile = Join-Path $RepoRoot "artifacts\release_state.json"
$LogDir = Join-Path $RepoRoot "artifacts\logs"
$LogFile = Join-Path $LogDir "weekly_release.log"

if ($RegisterWeeklyTask) {
    $ScriptPath = (Resolve-Path $PSCommandPath).Path
    $Action = New-ScheduledTaskAction -Execute "pwsh.exe" -Argument "-NoProfile -ExecutionPolicy Bypass -File `"$ScriptPath`"" -WorkingDirectory $RepoRoot.Path
    $Trigger = New-ScheduledTaskTrigger -Weekly -DaysOfWeek $TaskDay -At $TaskTime
    $Settings = New-ScheduledTaskSettingsSet -StartWhenAvailable -AllowStartIfOnBatteries -DontStopIfGoingOnBatteries
    Register-ScheduledTask -TaskName $TaskName -Action $Action -Trigger $Trigger -Settings $Settings -Description "Weekly check for latest YuuLuo/spirenet models and GitHub release of trained STS2 co-op models." -Force | Out-Null
    Write-Host "Registered weekly scheduled task '$TaskName' ($TaskDay at $TaskTime)." -ForegroundColor Green
    return
}

New-Item -ItemType Directory -Path $LogDir -Force | Out-Null
function Write-Log([string]$Message, [string]$Color = "Gray") {
    $line = "[$(Get-Date -Format 'yyyy-MM-dd HH:mm:ss')] $Message"
    Write-Host $line -ForegroundColor $Color
    Add-Content -Path $LogFile -Value $line -Encoding UTF8
}

Write-Log "=== Weekly SpireNet & Co-op Release Check ===" "Cyan"

# 1. Check upstream YuuLuo/spirenet latest release
$upstream = if (Test-Path $UpstreamFile) { Get-Content $UpstreamFile -Raw | ConvertFrom-Json } else { $null }
$integratedTag = if ($upstream) { [string]$upstream.integrated_tag } else { "v2.1" }
$upstreamRepo = if ($upstream) { [string]$upstream.repository } else { "YuuLuo/spirenet" }
$hasNewUpstream = $false
$latestUpstreamTag = ""
$latestUpstreamName = ""

try {
    $rawRelease = & gh api "repos/$upstreamRepo/releases/latest" 2>$null
    if ($LASTEXITCODE -eq 0 -and -not [string]::IsNullOrWhiteSpace($rawRelease)) {
        $rel = $rawRelease | ConvertFrom-Json
        $latestUpstreamTag = [string]$rel.tag_name
        $latestUpstreamName = [string]$rel.name
        if ($latestUpstreamTag -ne $integratedTag) {
            $hasNewUpstream = $true
            Write-Log "[NEW SPIRENET MODEL] $upstreamRepo latest=$latestUpstreamTag (integrated=$integratedTag) :: $latestUpstreamName" "Yellow"
        } else {
            Write-Log "SpireNet upstream is up to date ($integratedTag)." "Green"
        }
    } else {
        Write-Log "[WARN] Could not query gh api repos/$upstreamRepo/releases/latest" "Yellow"
    }
} catch {
    Write-Log "[WARN] Upstream SpireNet check failed: $($_.Exception.Message)" "Yellow"
}

# 2. Inspect trained co-op checkpoints and latest blind eval records
function Get-LatestEvalSummary([string]$EvalJsonlPath, [string]$PartyKey = "") {
    if (-not (Test-Path $EvalJsonlPath)) { return $null }
    $lines = Get-Content $EvalJsonlPath -ErrorAction SilentlyContinue | Where-Object { -not [string]::IsNullOrWhiteSpace($_) }
    if (-not $lines) { return $null }
    $parsed = $lines | ForEach-Object { $_ | ConvertFrom-Json }
    $best = $null
    foreach ($rec in $parsed) {
        if (-not [string]::IsNullOrWhiteSpace($PartyKey) -and $rec.by_party -and $rec.by_party.$PartyKey) {
            $wr = [double]$rec.by_party.$PartyKey.win_rate
            $games = [int]$rec.by_party.$PartyKey.games
            $wins = [int]$rec.by_party.$PartyKey.wins
            $floor = [double]$rec.by_party.$PartyKey.mean_floor
        } else {
            $wr = [double]$rec.win_rate
            $games = [int]$rec.games
            $wins = [int]$rec.wins
            $floor = [double]$rec.mean_floor
        }
        $row = [PSCustomObject]@{
            Updates = [int]$rec.updates
            WinRate = $wr
            Wins = $wins
            Games = $games
            MeanFloor = $floor
            Checkpoint = [string]$rec.checkpoint
        }
        if ($null -eq $best -or $row.WinRate -gt $best.WinRate -or ($row.WinRate -eq $best.WinRate -and $row.MeanFloor -gt $best.MeanFloor)) {
            $best = $row
        }
    }
    return $best
}

$coop4pPath = Join-Path $RepoRoot "artifacts\runs\spirenet_coop_a10_all6\ckpt\best_coop_4p_a10.pt"
$coop4pEval = Get-LatestEvalSummary (Join-Path $RepoRoot "artifacts\runs\spirenet_coop_a10_all6\autopilot_eval.jsonl") ""
$coop2pPath = Join-Path $RepoRoot "artifacts\runs\spirenet_coop_2p_a10_all6\ckpt\best_coop_2p_a10.pt"
$coop2pEval = Get-LatestEvalSummary (Join-Path $RepoRoot "artifacts\runs\spirenet_coop_2p_a10_all6\autopilot_eval.jsonl") "2p"

$coop4pHash = if (Test-Path $coop4pPath) { (Get-FileHash $coop4pPath -Algorithm SHA256).Hash.ToLowerInvariant() } else { "" }
$coop2pHash = if (Test-Path $coop2pPath) { (Get-FileHash $coop2pPath -Algorithm SHA256).Hash.ToLowerInvariant() } else { "" }

if ($coop4pEval) {
    Write-Log ("Co-op 4P/mixed best: {0:P1} ({1}/{2}, F{3:N1}, u={4}, hash={5})" -f $coop4pEval.WinRate, $coop4pEval.Wins, $coop4pEval.Games, $coop4pEval.MeanFloor, $coop4pEval.Updates, $coop4pHash.Substring(0, [Math]::Min(12, $coop4pHash.Length)))
}
if ($coop2pEval) {
    Write-Log ("Co-op 2P best:       {0:P1} ({1}/{2}, F{3:N1}, u={4}, hash={5})" -f $coop2pEval.WinRate, $coop2pEval.Wins, $coop2pEval.Games, $coop2pEval.MeanFloor, $coop2pEval.Updates, $coop2pHash.Substring(0, [Math]::Min(12, $coop2pHash.Length)))
}

$prevState = if (Test-Path $StateFile) { Get-Content $StateFile -Raw | ConvertFrom-Json } else { $null }
$prev4pHash = if ($prevState) { [string]$prevState.coop_4p_sha256 } else { "" }
$prev2pHash = if ($prevState) { [string]$prevState.coop_2p_sha256 } else { "" }

$min4p = [double]$MinCoop4pWr
$min2p = [double]$MinCoop2pWr
$new4pReady = ($coop4pHash -ne "") -and ($coop4pHash -ne $prev4pHash) -and ($null -eq $coop4pEval -or $coop4pEval.WinRate -ge $min4p)
$new2pReady = ($coop2pHash -ne "") -and ($coop2pHash -ne $prev2pHash) -and ($null -ne $coop2pEval -and $coop2pEval.WinRate -ge $min2p)

if (-not $Force -and -not $new4pReady -and -not $new2pReady) {
    Write-Log "No new qualified co-op model to release (use -Force to package/release anyway)." "Green"
    return
}

$tagDate = Get-Date -Format "yyyyMMdd-HHmm"
$releaseTag = "coop-models-$tagDate"
$archivePath = Join-Path $RepoRoot "dist\Sts2AiAutoPlay-$releaseTag.zip"

if ($DryRun) {
    Write-Log "[DRY-RUN] Would package player mod -> $archivePath and create GitHub Release '$releaseTag' (new4p=$new4pReady, new2p=$new2pReady, skipGH=$SkipGitHubRelease)." "Yellow"
    return
}

# 3. Build & package locally
Write-Log "Packaging Sts2AiAutoPlay with latest co-op models..." "Cyan"
& (Join-Path $PSScriptRoot "package_player_mod.ps1") -Dtype fp16
if ($LASTEXITCODE -ne 0) { throw "package_player_mod.ps1 failed" }

if (Test-Path $archivePath) { Remove-Item $archivePath -Force }
Compress-Archive -Path (Join-Path $RepoRoot "dist\Sts2AiAutoPlay\*") -DestinationPath $archivePath -Force
Write-Log "Created local release archive: $archivePath ($([math]::Round((Get-Item $archivePath).Length / 1MB, 1)) MB)" "Green"

# 4. Publish GitHub Release
if (-not $SkipGitHubRelease) {
    $notesLines = @(
        "Automated weekly co-op model release ($tagDate).",
        "",
        "### Model Summary",
        "- Upstream SpireNet integrated: **$integratedTag**" + $(if ($hasNewUpstream) { " (newer available: **$latestUpstreamTag** — pending parity port)" } else { " (up to date)" })
    )
    if ($coop4pEval) {
        $notesLines += ("- **COOP.snm (3P/4P A10 blind best)**: {0:P1} ({1}/{2}, avg F{3:N1}, u={4})" -f $coop4pEval.WinRate, $coop4pEval.Wins, $coop4pEval.Games, $coop4pEval.MeanFloor, $coop4pEval.Updates)
    }
    if ($coop2pEval) {
        $notesLines += ("- **COOP_2P.snm (2P A10 blind best)**: {0:P1} ({1}/{2}, avg F{3:N1}, u={4})" -f $coop2pEval.WinRate, $coop2pEval.Wins, $coop2pEval.Games, $coop2pEval.MeanFloor, $coop2pEval.Updates)
    }
    $notes = $notesLines -join "`n"

    $notesFile = Join-Path $LogDir "release_notes_$releaseTag.md"
    Set-Content -Path $notesFile -Value $notes -Encoding UTF8

    & gh release create $releaseTag $archivePath --title "Sts2AiAutoPlay Co-op Models ($tagDate)" --notes-file $notesFile
    if ($LASTEXITCODE -ne 0) { throw "gh release create failed for $releaseTag" }
    Write-Log "Published GitHub Release: $releaseTag" "Green"
}

$newState = [ordered]@{
    last_release_tag = $releaseTag
    released_at = (Get-Date).ToUniversalTime().ToString("o")
    coop_4p_sha256 = $coop4pHash
    coop_2p_sha256 = $coop2pHash
    upstream_integrated_tag = $integratedTag
    upstream_latest_seen_tag = $latestUpstreamTag
}
New-Item -ItemType Directory -Path (Split-Path $StateFile -Parent) -Force | Out-Null
$newState | ConvertTo-Json | Set-Content -Path $StateFile -Encoding UTF8
Write-Log "Updated release state: $StateFile" "Green"
