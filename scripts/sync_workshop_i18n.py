#!/usr/bin/env python3
"""Sync the 10-language Workshop titles and descriptions through the Steam API.

The upload itself needs a running Windows Steam client (Windows, or WSL calling into Windows);
--dry-run validates the text on any platform.
"""
from __future__ import annotations

import argparse
import shutil
from pathlib import Path

from release_common import (
    IS_WINDOWS, IS_WSL, REPO_ROOT, ScriptError, copy_files, read_json, run, run_script, windows_path,
    windows_stage,
)

PROJECT_DIR = REPO_ROOT / "src/Sts2Rl.WorkshopI18n"
TOOL = "Sts2Rl.WorkshopI18n"
DEFAULT_I18N_DIR = REPO_ROOT / "src/Sts2Rl.PlayerMod/workshop/i18n"
DEFAULT_MOD_ID_FILE = REPO_ROOT / "dist/Sts2AiAutoPlay_Workshop/mod_id.txt"


def build(configuration: str, *, skip: bool, windows: bool) -> Path:
    """The tool's .exe where Steam is reachable, its portable .dll on plain Linux or dry runs."""
    out = PROJECT_DIR / "bin" / configuration / ("win-x64" if windows else "portable")
    if not skip:
        target = ["-r", "win-x64", "--self-contained", "false"] if windows else []
        run(["dotnet", "build", PROJECT_DIR / f"{TOOL}.csproj", "-c", configuration, *target, "-o", out])
    program = out / f"{TOOL}.{'exe' if windows else 'dll'}"
    if not program.is_file():
        raise ScriptError(f"Built tool not found: {program}")
    return program


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--item-id")
    parser.add_argument("--mod-id-file", type=Path, default=DEFAULT_MOD_ID_FILE)
    parser.add_argument("--i18n-dir", type=Path, default=DEFAULT_I18N_DIR)
    parser.add_argument("--languages", help="Comma-separated Steam language codes, e.g. schinese,english.")
    parser.add_argument("--change-note")
    parser.add_argument("--no-change-note", action="store_true", help="Submit an empty changeNote.")
    parser.add_argument("--app-id", default="2868840")
    parser.add_argument("--configuration", choices=("Debug", "Release"), default="Release")
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--skip-build", action="store_true")
    args = parser.parse_args(argv)

    if not (IS_WINDOWS or IS_WSL or args.dry_run):
        raise ScriptError("Uploading Workshop text needs Windows or WSL; only --dry-run works here.")
    via_windows = IS_WSL and not args.dry_run
    program = build(args.configuration, skip=args.skip_build, windows=IS_WINDOWS or via_windows)
    version = read_json(REPO_ROOT / "src/Sts2Rl.PlayerMod/Sts2AiAutoPlay.json")["version"]

    def command(executable: list, i18n_dir: Path, mod_id_file: Path, convert=str) -> list:
        options = ["--i18n-dir", convert(i18n_dir), "--mod-id-file", convert(mod_id_file), "--app-id", args.app_id,
                   "--version", version]
        for flag, value in (("--item-id", args.item_id), ("--languages", args.languages),
                            ("--change-note", args.change_note)):
            if value:
                options += [flag, value]
        if args.no_change_note:
            options.append("--no-change-note")
        return [*executable, *options, *(["--dry-run"] if args.dry_run else [])]

    i18n_dir, mod_id_file = args.i18n_dir.resolve(), args.mod_id_file.resolve()
    if not via_windows:
        executable = [program] if IS_WINDOWS else ["dotnet", program]
        run(command(executable, i18n_dir, mod_id_file))
        return
    with windows_stage() as stage:
        copy_files(program.parent, stage / "tool")
        copy_files(i18n_dir, stage / "i18n")
        if mod_id_file.is_file():
            shutil.copyfile(mod_id_file, stage / "mod_id.txt")
        executable = [stage / "tool" / program.name]
        run(command(executable, stage / "i18n", stage / "mod_id.txt", windows_path), cwd=stage / "tool")


if __name__ == "__main__":
    run_script(main)
