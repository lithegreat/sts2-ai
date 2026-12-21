param(
    [Parameter(Mandatory = $true)]
    [string]$Version,
    [string]$ChangeNote = "",
    [switch]$Push,
    [switch]$PackageAndUpload = $true,
    [switch]$UploadWorkshop = $true,
    [switch]$SyncWorkshopI18n = $true,
    [string]$ModUploaderPath = "",
    [switch]$DryRun,
    [switch]$AllowDirty,
    [string]$Dtype = "fp16"
)

$ErrorActionPreference = "Stop"
$RepoRoot = Resolve-Path (Join-Path $PSScriptRoot "..")
$CleanVersion = $Version.TrimStart("v")
if ($CleanVersion -notmatch '^\d+\.\d+\.\d+(-[0-9A-Za-z.-]+)?$') {
    throw "Invalid SemVer version '$Version'. Expected format: 0.2.0 or 0.2.0-rc.1"
}
$Tag = "v$CleanVersion"

$ManifestPath = Join-Path $RepoRoot "src\Sts2Rl.PlayerMod\Sts2AiAutoPlay.json"
$WorkshopJsonPath = Join-Path $RepoRoot "src\Sts2Rl.PlayerMod\workshop\workshop.json"
$ChangelogPath = Join-Path $RepoRoot "CHANGELOG.md"
$IsPrerelease = $CleanVersion.Contains("-")
$TargetVisibility = if ($IsPrerelease) { "friends_only" } else { "public" }

Push-Location $RepoRoot
try {
    $existingTag = & git tag -l $Tag
    if ($existingTag) {
        Write-Host "[WARN] Git tag '$Tag' already exists locally." -ForegroundColor Yellow
    }

    if (-not $AllowDirty -and -not $DryRun) {
        $dirty = & git status --porcelain
        if ($dirty) {
            throw "Working tree is not clean. Commit or stash changes first (or use -DryRun / -AllowDirty)."
        }
    }

    # Check CHANGELOG section
    $hasChangelogEntry = $false
    if (Test-Path $ChangelogPath) {
        $cl = Get-Content $ChangelogPath -Raw -Encoding UTF8
        $escaped = [regex]::Escape($CleanVersion)
        if ($cl -match "(?m)^## \[$escaped\]") {
            $hasChangelogEntry = $true
        }
    }
    if (-not $hasChangelogEntry) {
        Write-Host "[WARN] CHANGELOG.md has no '## [$CleanVersion]' section yet. Release workflow will fall back to workshop.json changeNote." -ForegroundColor Yellow
    }

    # 1. Update Sts2AiAutoPlay.json version
    $manifest = Get-Content $ManifestPath -Raw -Encoding UTF8 | ConvertFrom-Json
    $oldVersion = [string]$manifest.version
    if ($DryRun) {
        Write-Host "[DRY-RUN] Would bump $ManifestPath version: $oldVersion -> $CleanVersion" -ForegroundColor Yellow
    } else {
        $manifest.version = $CleanVersion
        $manifest | ConvertTo-Json -Depth 10 | Set-Content -Path $ManifestPath -Encoding UTF8
        Write-Host "Updated $ManifestPath version: $oldVersion -> $CleanVersion" -ForegroundColor Green
    }

    # 2. Update workshop.json visibility (public for stable, friends_only for pre-release) and optional changeNote
    $ws = Get-Content $WorkshopJsonPath -Raw -Encoding UTF8 | ConvertFrom-Json
    $oldVisibility = [string]$ws.visibility
    if ($DryRun) {
        Write-Host "[DRY-RUN] Would set $WorkshopJsonPath visibility: $oldVisibility -> $TargetVisibility" -ForegroundColor Yellow
        if (-not [string]::IsNullOrWhiteSpace($ChangeNote)) {
            Write-Host "[DRY-RUN] Would update $WorkshopJsonPath changeNote -> $ChangeNote" -ForegroundColor Yellow
        }
    } else {
        $ws.visibility = $TargetVisibility
        if (-not [string]::IsNullOrWhiteSpace($ChangeNote)) {
            $ws.changeNote = $ChangeNote
        }
        $ws | ConvertTo-Json -Depth 10 | Set-Content -Path $WorkshopJsonPath -Encoding UTF8
        Write-Host "Updated $WorkshopJsonPath (visibility=$TargetVisibility)." -ForegroundColor Green
    }

    # 3. Commit & tag
    if (-not $existingTag) {
        if ($DryRun) {
            Write-Host "[DRY-RUN] Would commit version bump and create annotated tag '$Tag'" -ForegroundColor Yellow
        } else {
            $stageFiles = @($ManifestPath, $WorkshopJsonPath)
            if ($hasChangelogEntry) { $stageFiles += $ChangelogPath }
            & git add -- $stageFiles
            $staged = & git diff --cached --name-only
            if ($staged) {
                & git commit -m "chore(release): prepare $Tag"
                if ($LASTEXITCODE -ne 0) { throw "git commit failed" }
            }
            $tagMsg = if (-not [string]::IsNullOrWhiteSpace($ChangeNote)) { "Release $Tag`n`n$ChangeNote" } else { "Release $Tag" }
            & git tag -a $Tag -m $tagMsg
            if ($LASTEXITCODE -ne 0) { throw "git tag failed" }
            Write-Host "Created annotated tag '$Tag'." -ForegroundColor Green
        }
    }

    # 4. Optionally push branch & tag (triggers .github/workflows/release.yml)
    if ($Push) {
        if ($DryRun) {
            Write-Host "[DRY-RUN] Would run: git push origin HEAD && git push origin $Tag" -ForegroundColor Yellow
        } else {
            & git push origin HEAD
            if ($LASTEXITCODE -ne 0) { throw "git push HEAD failed" }
            & git push origin $Tag
            if ($LASTEXITCODE -ne 0) { throw "git push $Tag failed" }
            Write-Host "Pushed '$Tag' to origin (GitHub Actions release workflow triggered)." -ForegroundColor Green
        }
    } else {
        Write-Host "Next step: git push origin HEAD && git push origin $Tag" -ForegroundColor Cyan
    }

    # 5. Optionally build local Mod package, upload ZIP to GitHub Release, and/or publish to Steam Workshop
    $WorkshopDir = Join-Path $RepoRoot "dist\Sts2AiAutoPlay_Workshop"
    $WorkshopDistJson = Join-Path $WorkshopDir "workshop.json"
    $needsPackage = $PackageAndUpload -or $UploadWorkshop

    if ($needsPackage) {
        if ($DryRun) {
            Write-Host "[DRY-RUN] Would run package_player_mod.ps1 -Dtype $Dtype" -ForegroundColor Yellow
        } else {
            & (Join-Path $PSScriptRoot "package_player_mod.ps1") -Dtype $Dtype
            if ($LASTEXITCODE -ne 0) { throw "package_player_mod.ps1 failed" }
        }
    }

    if ($PackageAndUpload) {
        $archivePath = Join-Path $RepoRoot "dist\Sts2AiAutoPlay-$Tag.zip"
        if ($DryRun) {
            Write-Host "[DRY-RUN] Would zip dist\Sts2AiAutoPlay\* -> $archivePath and upload to GitHub Release '$Tag'" -ForegroundColor Yellow
        } else {
            if (Test-Path $archivePath) { Remove-Item $archivePath -Force }
            Compress-Archive -Path (Join-Path $RepoRoot "dist\Sts2AiAutoPlay\*") -DestinationPath $archivePath -Force
            Write-Host "Created archive: $archivePath ($([math]::Round((Get-Item $archivePath).Length / 1MB, 1)) MB)" -ForegroundColor Green

            & gh release view $Tag *> $null
            if ($LASTEXITCODE -eq 0) {
                & gh release upload $Tag $archivePath --clobber
                if ($LASTEXITCODE -ne 0) { throw "gh release upload failed" }
                Write-Host "Uploaded $archivePath to GitHub Release '$Tag'." -ForegroundColor Green
            } else {
                Write-Host "[INFO] GitHub Release '$Tag' not created yet. Push tag first (or run with -Push), then run:" -ForegroundColor Yellow
                Write-Host "  gh release upload $Tag `"$archivePath`" --clobber" -ForegroundColor Yellow
            }
        }
    }

    if ($UploadWorkshop) {
        # Ensure dist\Sts2AiAutoPlay_Workshop\workshop.json receives the target visibility & new changeNote
        # (package_player_mod.ps1 preserves existing workshop.json at workspace root).
        if ($DryRun) {
            Write-Host "[DRY-RUN] Would sync visibility=$TargetVisibility$(if ($ChangeNote) { ' and changeNote' }) into $WorkshopDistJson" -ForegroundColor Yellow
        } elseif (Test-Path $WorkshopDistJson) {
            $wsDist = Get-Content $WorkshopDistJson -Raw -Encoding UTF8 | ConvertFrom-Json
            $wsDist.visibility = $TargetVisibility
            if (-not [string]::IsNullOrWhiteSpace($ChangeNote)) {
                $wsDist.changeNote = $ChangeNote
            }
            $wsDist | ConvertTo-Json -Depth 10 | Set-Content -Path $WorkshopDistJson -Encoding UTF8
            Write-Host "Synced visibility=$TargetVisibility into $WorkshopDistJson." -ForegroundColor Green
        }

        $resolvedUploader = $ModUploaderPath
        if ([string]::IsNullOrWhiteSpace($resolvedUploader)) {
            $cmd = Get-Command "ModUploader.exe" -ErrorAction SilentlyContinue
            if ($cmd) {
                $resolvedUploader = $cmd.Source
            } else {
                foreach ($cand in @(
                    (Join-Path $RepoRoot ".tools\sts2-mod-uploader\ModUploader.exe"),
                    (Join-Path $RepoRoot ".tools\ModUploader.exe"),
                    (Join-Path $RepoRoot "runtime\tools\ModUploader.exe")
                )) {
                    if (Test-Path $cand) { $resolvedUploader = $cand; break }
                }
            }
        }

        if ($DryRun) {
            $displayUploader = if ($resolvedUploader) { $resolvedUploader } else { "ModUploader.exe" }
            Write-Host "[DRY-RUN] Would run: $displayUploader upload -w `"$WorkshopDir`"" -ForegroundColor Yellow
        } else {
            if ([string]::IsNullOrWhiteSpace($resolvedUploader) -or -not (Test-Path $resolvedUploader)) {
                throw "ModUploader.exe not found in PATH or .tools\. Pass -ModUploaderPath <path\to\ModUploader.exe>."
            }
            Write-Host "Uploading Workshop workspace via $resolvedUploader ..." -ForegroundColor Cyan
            & $resolvedUploader upload -w $WorkshopDir
            if ($LASTEXITCODE -ne 0) { throw "ModUploader.exe upload failed (exit code $LASTEXITCODE)" }
            Write-Host "Workshop upload completed." -ForegroundColor Green
        }
    }

    if ($SyncWorkshopI18n) {
        $i18nScript = Join-Path $PSScriptRoot "sync_workshop_i18n.ps1"
        if ($DryRun) {
            Write-Host "[DRY-RUN] Would run: $i18nScript$(if ($ChangeNote) { ' -ChangeNote <...>' })" -ForegroundColor Yellow
        } else {
            $i18nArgs = @{}
            if (-not [string]::IsNullOrWhiteSpace($ChangeNote)) {
                $i18nArgs["ChangeNote"] = $ChangeNote
            }
            & $i18nScript @i18nArgs
            if ($LASTEXITCODE -ne 0) { throw "sync_workshop_i18n.ps1 failed" }
            Write-Host "Workshop i18n sync completed." -ForegroundColor Green
        }
    }
} finally {
    Pop-Location
}
