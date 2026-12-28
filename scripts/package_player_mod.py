#!/usr/bin/env python3
"""Build the mod, export the .snm models, create the installer and the audited Steam Workshop workspace."""
from __future__ import annotations

import argparse
import json
import shutil
import sys
from pathlib import Path

from release_common import (
    REPO_ROOT, ScriptError, data_path, python_env, run, run_script, venv_python,
)

sys.path.insert(0, str(REPO_ROOT / "python"))
from sts2_export.model_release import RELEASE_MANIFEST_NAME, archive_release, load_release  # noqa: E402

MOD_PROJECT = REPO_ROOT / "src/Sts2Rl.PlayerMod/Sts2AiAutoPlay.csproj"
AUDIT_PROJECT = REPO_ROOT / "third_party/sts2-ai-core/src/Sts2Rl.PeAudit/Sts2Rl.PeAudit.csproj"
WORKSHOP_TEMPLATE_DIR = REPO_ROOT / "src/Sts2Rl.PlayerMod/workshop"
DEFAULT_OUT_DIR = REPO_ROOT / "dist/Sts2AiAutoPlay"
DEFAULT_WORKSHOP_DIR = REPO_ROOT / "dist/Sts2AiAutoPlay_Workshop"
WEIGHTS_DIR = REPO_ROOT / ".tools/spirenet-weights"
ROLES = ("IRONCLAD", "SILENT", "DEFECT", "REGENT", "NECROBINDER", "FOOL")
CORE_FILES = (
    "Sts2AiAutoPlay.json",
    "Sts2AiAutoPlay.dll",
    "Sts2Rl.Inference.dll",
    "Sts2Rl.SpireObs.dll",
    "THIRD_PARTY_NOTICES.md",
    "LICENSE",
)
DATA_FILES = (
    "data/spirenet/vocab.json",
    "data/spirenet/fair-localization-eng.json",
    *sorted(f"data/i18n/{p.name}" for p in (REPO_ROOT / "src/Sts2Rl.PlayerMod/i18n").glob("*.json")),
)
FORBIDDEN_CONTENT = (".bat", ".cmd", ".exe", ".ps1", ".py", ".sh", ".so", ".dylib", ".pdb", ".deps.json")

INSTALL_BAT = r"""@echo off
setlocal
title Install STS2 Deep RL Auto-Play ^& AI Advisor Mod
chcp 65001 >nul

set "MOD_SRC=%~dp0"
set "GAME_DIR="
set "STEAM="

rem Ask Steam where it is installed, then search every library it knows about.
for /f "tokens=2,*" %%A in ('reg query "HKCU\Software\Valve\Steam" /v SteamPath 2^>nul ^| find "SteamPath"') do set "STEAM=%%B"
if not defined STEAM goto :ask
set "STEAM=%STEAM:/=\%"
call :check_library "%STEAM%"
if exist "%STEAM%\steamapps\libraryfolders.vdf" (
    for /f "usebackq tokens=1,*" %%A in ("%STEAM%\steamapps\libraryfolders.vdf") do if "%%~A"=="path" call :check_library %%B
)
if defined GAME_DIR goto :found

:ask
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
if not exist "%DEST%\data\i18n" mkdir "%DEST%\data\i18n"
copy /Y "%MOD_SRC%Sts2AiAutoPlay.dll" "%DEST%\" >nul
copy /Y "%MOD_SRC%Sts2AiAutoPlay.json" "%DEST%\" >nul
copy /Y "%MOD_SRC%Sts2Rl.Inference.dll" "%DEST%\" >nul
copy /Y "%MOD_SRC%Sts2Rl.SpireObs.dll" "%DEST%\" >nul
if exist "%MOD_SRC%THIRD_PARTY_NOTICES.md" copy /Y "%MOD_SRC%THIRD_PARTY_NOTICES.md" "%DEST%\" >nul
if exist "%MOD_SRC%LICENSE" copy /Y "%MOD_SRC%LICENSE" "%DEST%\" >nul
if exist "%MOD_SRC%data\spirenet\vocab.json" copy /Y "%MOD_SRC%data\spirenet\vocab.json" "%DEST%\data\spirenet\" >nul
if exist "%MOD_SRC%data\spirenet\fair-localization-eng.json" copy /Y "%MOD_SRC%data\spirenet\fair-localization-eng.json" "%DEST%\data\spirenet\" >nul
if exist "%MOD_SRC%data\i18n\*.json" copy /Y "%MOD_SRC%data\i18n\*.json" "%DEST%\data\i18n\" >nul
if exist "%MOD_SRC%models\*.snm" (
    if not exist "%DEST%\models" mkdir "%DEST%\models"
    rem A COOP_2P.snm left by an older version would still win the 2P routing.
    if not exist "%MOD_SRC%models\COOP_2P.snm" if exist "%DEST%\models\COOP_2P.snm" del /Q "%DEST%\models\COOP_2P.snm"
    copy /Y "%MOD_SRC%models\*.snm" "%DEST%\models\" >nul
)

echo.
echo [SUCCESS] Installed! Launch Slay the Spire 2 and enable Mods in Settings.
echo Hotkeys in-game:
echo   F7  = Step Once (execute 1 best AI action immediately)
echo   F8  = Cycle Mode (OFF / ADVISOR / AUTO COMBAT / AUTO FULL RUN)
echo   F9  = Cycle Auto-Play Speed (0.10s / 0.25s / 0.45s / 0.80s / 1.50s / 2.50s)
echo   F10 = Collapse / Expand AI HUD Panel
echo Built-in models: 6 solo SpireNet specialists (models\^<CHARACTER^>.snm) + co-op (models\COOP.snm).
echo.
pause
exit /b 0

:check_library
set "LIB=%~1"
set "LIB=%LIB:\\=\%"
if exist "%LIB%\steamapps\common\Slay the Spire 2\SlayTheSpire2.exe" set "GAME_DIR=%LIB%\steamapps\common\Slay the Spire 2"
exit /b 0
"""

README_TXT = r"""STS2 Deep RL Auto-Play & AI Advisor Mod (Sts2AiAutoPlay)
=======================================================

Features:
- Zero external dependencies (no Python, PyTorch, CUDA, or native C++ DLLs required).
- Pure .NET 9 SIMD neural inference on CPU.
- Full Steam Workshop compliance: pure managed C#, zero native/PInvoke/process calls,
  and all asset/settings I/O routed through MegaCrit's official ModStorage API.
- Supports Singleplayer & Multiplayer Co-op (uses official ActionQueueSynchronizer,
  VoteForMapCoordAction, and MerchantSynchronizer; only controls local player).
- Automatic mode-aware model loading: singleplayer uses dedicated per-character v2.2 specialist
  models (models\<CHARACTER>.snm); multiplayer co-op automatically switches to the co-op model
  (models\COOP.snm).
- Built-in player-side UXGuard (prevents pointless potion discards, prioritizes free
  gold/relic rewards, bans detected non-combat loops), duplicate-action suppression,
  and auto-pause after 5 consecutive execution failures.
- Modern draggable HUD overlay: drag header to reposition (persisted via official
  ModStorage), double-click header to reset, segmented mode switcher, clickable Top-5
  recommendations with probability bars and per-option win rate changes (solo & co-op),
  KPI cards (Win% with latest delta / Value / Est.HP / +Floors), adjustable delta
  threshold, opacity cycle, separate win-rate and probability floating badge toggles,
  unknown-card / unsupported-character notices, and a compact top-move mode.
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
  Built-in co-op weights are SpireNet-Universal
  (https://github.com/plebrother/spirenet-universal) by plebrother, used under the MIT License.
  See THIRD_PARTY_NOTICES.md for the full license text.
"""


def write_installer(out_dir: Path) -> None:
    # Players run these on Windows: cmd.exe needs CRLF to resolve labels reliably.
    (out_dir / "Install_Sts2AiAutoPlay.bat").write_text(INSTALL_BAT, encoding="ascii", newline="\r\n")
    (out_dir / "README.txt").write_text(README_TXT, encoding="utf-8", newline="\r\n")


def build_mod(out_dir: Path, debug: bool = False) -> None:
    run(["dotnet", "build", MOD_PROJECT, "-c", "Release", *(["-p:DebugLog=true"] if debug else [])])
    # Drop compiler byproducts and legacy leftovers from the local distribution folder.
    for stale in (*out_dir.glob("*.pdb"), *out_dir.glob("*.deps.json")):
        stale.unlink()
    for legacy in ("model.s2m", "Sts2Rl.Contracts.dll", "Sts2Rl.GameCore.dll", "data/vocab_v1.json"):
        (out_dir / legacy).unlink(missing_ok=True)


def export_snm(checkpoint: Path, models_dir: Path, name: str, dtype: str, outcome_head: str | None = None) -> None:
    models_dir.mkdir(parents=True, exist_ok=True)
    run(
        [venv_python(), "-m", "sts2_export.export_spirenet", "--checkpoint", checkpoint,
         "--output", models_dir / f"{name}.snm", "--dtype", dtype, "--character", name,
         *(["--outcome-head", outcome_head] if outcome_head else [])],
        env=python_env(),
    )


def export_solo_models(args: argparse.Namespace, models_dir: Path) -> None:
    """One explicit checkpoint, else the per-character v2.2/v2.1 directory, else the single v2.0 IRONCLAD."""
    if args.spirenet_checkpoint and args.spirenet_checkpoint.is_file():
        export_snm(args.spirenet_checkpoint, models_dir, args.spirenet_character.upper(), args.dtype)
        return
    source = args.spirenet_dir
    if source is None:
        source = next((d for d in (WEIGHTS_DIR / "v2.2", WEIGHTS_DIR / "v2.1") if d.is_dir()), None)
    if source is not None and source.is_dir():
        for role in ROLES:
            matches = [p for p in source.glob("*.pt") if role in p.stem.upper()]
            if matches:
                export_snm(max(matches, key=lambda p: p.stat().st_mtime), models_dir, role, args.dtype)
    elif (WEIGHTS_DIR / "ironclad-4m-ema.pt").is_file():
        export_snm(WEIGHTS_DIR / "ironclad-4m-ema.pt", models_dir, "IRONCLAD", args.dtype)


def released_coop_models(manifest: Path | None = None) -> dict:
    """What ``sts2_rl.coop_gate`` released, else the pinned universal weights."""
    if manifest is not None and not manifest.is_file():
        raise ScriptError(f"Release manifest not found: {manifest}")
    try:
        return load_release(
            manifest or data_path(f"artifacts/{RELEASE_MANIFEST_NAME}"),
            data_path("third_party/spirenet-universal/weights"),
        )
    except (OSError, ValueError) as exc:
        raise ScriptError(str(exc)) from None


def package_archived_release(tag: str, package_args: list[str], release: dict | None = None) -> None:
    """Package a published release from archived copies of its co-op models (``artifacts/models``)."""
    try:
        manifest = archive_release(release or released_coop_models(), data_path("artifacts") / "models", tag)
    except (OSError, ValueError) as exc:
        raise ScriptError(str(exc)) from None
    print(f"Archived the release models: {manifest}")
    main([*package_args, "--coop-manifest", str(manifest)])


def export_coop_models(args: argparse.Namespace, models_dir: Path) -> None:
    """COOP.snm (3P/4P) and COOP_2P.snm; without explicit paths the released models are used."""
    chosen = {"coop": args.coop_checkpoint, "coop_2p": args.coop_2p_checkpoint}
    heads: dict[str, str] = {}  # only for released checkpoints, not explicitly given ones
    if None in chosen.values():
        release = released_coop_models(args.coop_manifest)
        for note in release["notes"]:
            print(f"  [WARN] {note}")
        for slot, path in chosen.items():
            if path is None and release.get(slot):
                chosen[slot] = Path(release[slot]["checkpoint"])
                if head := release[slot].get("outcome_head"):
                    heads[slot] = head
    for slot, name in (("coop", "COOP"), ("coop_2p", "COOP_2P")):
        checkpoint = chosen[slot]
        if checkpoint is not None and checkpoint.is_file():
            print(f"  Exporting co-op model -> {name}.snm ({checkpoint})...")
            export_snm(checkpoint, models_dir, name, args.dtype, heads.get(slot))
        elif name == "COOP":
            print("  [WARN] No co-op checkpoint; multiplayer falls back to the per-character .snm models.")


def build_workshop(out_dir: Path, workshop_dir: Path) -> None:
    """Rebuild content/ cleanly; mod_id.txt, uploaded_content.txt and workshop.json at the root are kept."""
    content = workshop_dir / "content"
    if content.exists():
        shutil.rmtree(content)
    content.mkdir(parents=True)
    for name in (*CORE_FILES, *DATA_FILES):
        if not (out_dir / name).is_file():
            raise ScriptError(f"Missing required mod artifact: {out_dir / name}")
        (content / name).parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(out_dir / name, content / name)
    models = sorted((out_dir / "models").glob("*.snm"))
    if models:
        (content / "models").mkdir()
        for model in models:
            shutil.copyfile(model, content / "models" / model.name)
    for name in ("workshop.json", "description.txt", "image.png"):
        template = WORKSHOP_TEMPLATE_DIR / name
        if not template.is_file():
            raise ScriptError(f"Missing Workshop template asset: {template}")
        if name == "workshop.json" and (workshop_dir / name).exists():
            continue
        shutil.copyfile(template, workshop_dir / name)


def audit_workshop(workshop_dir: Path) -> None:
    content = workshop_dir / "content"
    image_bytes = (workshop_dir / "image.png").stat().st_size
    if image_bytes >= 2**20:
        raise ScriptError(f"Workshop image.png must be < 1 MB (actual: {image_bytes} bytes)")
    forbidden = [p for p in content.rglob("*") if p.is_file() and p.name.lower().endswith(FORBIDDEN_CONTENT)]
    if forbidden:
        raise ScriptError(f"Forbidden files inside Workshop content/: {', '.join(map(str, forbidden))}")
    manifest = json.loads((content / "Sts2AiAutoPlay.json").read_text(encoding="utf-8-sig"))
    for dll in manifest["extra_dlls"]:
        if not (content / dll).is_file():
            raise ScriptError(f"Manifest extra_dll missing in content/: {dll}")
    run(["dotnet", "run", "--project", AUDIT_PROJECT, "-c", "Release", "--", content])


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--spirenet-dir", type=Path, help="Folder of per-character checkpoints.")
    parser.add_argument("--spirenet-checkpoint", type=Path, help="Export only this single-character checkpoint.")
    parser.add_argument("--spirenet-character", default="IRONCLAD")
    parser.add_argument("--coop-checkpoint", type=Path)
    parser.add_argument("--coop-2p-checkpoint", type=Path)
    parser.add_argument("--coop-manifest", type=Path,
                        help=f"Release manifest written by training (default: artifacts/{RELEASE_MANIFEST_NAME}).")
    parser.add_argument("--skip-coop-model", action="store_true")
    parser.add_argument("--dtype", choices=("int8", "fp16", "fp32"), default="int8")
    parser.add_argument("--out-dir", type=Path, default=DEFAULT_OUT_DIR)
    parser.add_argument("--workshop-dir", type=Path, default=DEFAULT_WORKSHOP_DIR)
    parser.add_argument("--debug", action="store_true", help="Compile in diagnostic logging to godot.log.")
    args = parser.parse_args(argv)
    # Child processes run from the repository root, so resolve caller-relative paths first.
    for name, value in vars(args).items():
        if isinstance(value, Path):
            setattr(args, name, value.resolve())
    out_dir: Path = args.out_dir
    workshop_dir: Path = args.workshop_dir

    print(f"[1/5] Building Sts2AiAutoPlay (Release{', debug logging on' if args.debug else ''})...")
    build_mod(out_dir, args.debug)

    print(f"[2/5] Exporting SpireNet .snm models ({args.dtype})...")
    models_dir = out_dir / "models"
    for stale in models_dir.glob("*"):
        if stale.is_file():
            stale.unlink()
    export_solo_models(args, models_dir)
    if not args.skip_coop_model:
        export_coop_models(args, models_dir)

    print("[3/5] Generating the one-click installer and README...")
    write_installer(out_dir)

    print(f"[4/5] Building a clean Steam Workshop workspace ({workshop_dir})...")
    build_workshop(out_dir, workshop_dir)

    print("[5/5] Running the Steam Workshop rules self-audit...")
    audit_workshop(workshop_dir)

    print(f"\nLocal installer folder: {out_dir}")
    print(f"Steam Workshop workspace: {workshop_dir}")
    for file in sorted(p for p in workshop_dir.rglob("*") if p.is_file()):
        print(f"  {file.relative_to(workshop_dir).as_posix():<45} {file.stat().st_size:>12}")
    print("Upload and sync the 10-language text with scripts/release.py or see docs/RELEASE.md.")


if __name__ == "__main__":
    run_script(main)
