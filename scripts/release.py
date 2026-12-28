#!/usr/bin/env python3
"""Bump the version, tag, push, and publish to GitHub Releases and the Steam Workshop."""
from __future__ import annotations

import argparse
import re
import shutil
import time
from pathlib import Path

import package_player_mod
import sync_workshop_i18n
from release_common import (
    IS_WINDOWS, IS_WSL, REPO_ROOT, ScriptError, capture, copy_files, make_zip, read_json, run, run_script,
    versioned_change_note, windows_path, windows_stage, windows_temp_dir, write_json,
)

MANIFEST = REPO_ROOT / "src/Sts2Rl.PlayerMod/Sts2AiAutoPlay.json"
WORKSHOP_JSON = REPO_ROOT / "src/Sts2Rl.PlayerMod/workshop/workshop.json"
CHANGELOG = REPO_ROOT / "CHANGELOG.md"
WORKSHOP_DIR = package_player_mod.DEFAULT_WORKSHOP_DIR
UPLOADER_PLACES = (".tools/sts2-mod-uploader", ".tools", "runtime/tools")
RELEASE_WAIT_S = 600


def find_uploader(explicit: Path | None) -> Path:
    if explicit:
        if not explicit.is_file():
            raise ScriptError(f"ModUploader not found: {explicit}")
        return explicit.resolve()
    on_path = shutil.which("ModUploader.exe")
    candidates = [Path(on_path)] if on_path else []
    candidates += [REPO_ROOT / place / "ModUploader.exe" for place in UPLOADER_PLACES]
    for candidate in candidates:
        if candidate.is_file():
            return candidate
    raise ScriptError("ModUploader.exe not found in PATH or .tools/. Pass --mod-uploader <path>.")


def upload_workshop(uploader: Path, workspace: Path) -> None:
    if not IS_WSL:
        run([uploader, "upload", "-w", workspace])
        return
    with windows_stage() as stage:
        (stage / "uploader").mkdir()
        for file in uploader.parent.iterdir():
            if file.is_file() and file.suffix.lower() in (".exe", ".dll", ".txt"):
                shutil.copyfile(file, stage / "uploader" / file.name)
        copy_files(workspace, stage / "workshop")
        try:
            run([stage / "uploader" / uploader.name, "upload", "-w", windows_path(stage / "workshop")],
                cwd=stage / "uploader")
        finally:
            # A first upload creates the item ID; losing it would create a duplicate item next time.
            for name in ("mod_id.txt", "uploaded_content.txt"):
                if (stage / "workshop" / name).is_file():
                    shutil.copyfile(stage / "workshop" / name, workspace / name)


def wait_for_release(tag: str) -> bool:
    """The tag push triggers release.yml, which creates the GitHub Release a little later."""
    deadline = time.monotonic() + RELEASE_WAIT_S
    while capture(["gh", "release", "view", tag]) is None:
        if time.monotonic() > deadline:
            return False
        time.sleep(15)
    return True


def commit_and_tag(tag: str, change_note: str, has_changelog_entry: bool) -> None:
    files = [MANIFEST, WORKSHOP_JSON, *([CHANGELOG] if has_changelog_entry else [])]
    run(["git", "add", "--", *files])
    if (capture(["git", "diff", "--cached", "--name-only"]) or "").strip():
        run(["git", "commit", "-m", f"chore(release): prepare {tag}"])
    message = f"Release {tag}\n\n{change_note}" if change_note else f"Release {tag}"
    run(["git", "tag", "-a", tag, "-m", message])
    print(f"Created annotated tag '{tag}'.")


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--version", required=True, help="SemVer, e.g. 0.2.0 or 0.2.0-rc.1.")
    parser.add_argument("--change-note", default="")
    parser.add_argument("--push", action="store_true", help="Push the branch and tag (triggers release.yml).")
    parser.add_argument("--no-package-upload", dest="package_upload", action="store_false",
                        help="Do not zip the mod or upload it to the GitHub Release.")
    parser.add_argument("--workshop", action=argparse.BooleanOptionalAction,
                        help="Upload to the Steam Workshop (default: stable versions only).")
    parser.add_argument("--i18n", action=argparse.BooleanOptionalAction,
                        help="Sync the Workshop titles and descriptions (default: stable versions only).")
    parser.add_argument("--mod-uploader", type=Path)
    parser.add_argument("--dtype", choices=("int8", "fp16", "fp32"), default="int8")
    parser.add_argument("--debug", action="store_true", help="Publish a build with diagnostic logging.")
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--allow-dirty", action="store_true")
    args = parser.parse_args(argv)

    version = args.version.removeprefix("v")
    if not re.fullmatch(r"\d+\.\d+\.\d+(-[0-9A-Za-z.-]+)?", version):
        raise ScriptError(f"Invalid SemVer version '{args.version}'. Expected 0.2.0 or 0.2.0-rc.1")
    tag = f"v{version}"
    # Pre-releases are GitHub-only unless asked: uploading one makes the single Workshop item friends_only.
    prerelease = "-" in version
    upload = not prerelease if args.workshop is None else args.workshop
    sync_i18n = not prerelease if args.i18n is None else args.i18n
    touch_workshop = upload or not prerelease
    visibility = "friends_only" if prerelease else "public"
    dry = args.dry_run

    # Fail before anything is tagged or pushed if a later Windows-only step cannot run.
    uploader = None
    if not dry:
        if (upload or sync_i18n) and not (IS_WINDOWS or IS_WSL):
            raise ScriptError("Workshop steps need Windows or WSL; pass --no-workshop --no-i18n.")
        if (upload or sync_i18n) and IS_WSL:
            windows_temp_dir()  # needs cmd.exe on PATH
        if upload:
            uploader = find_uploader(args.mod_uploader)

    existing_tag = (capture(["git", "tag", "-l", tag]) or "").strip()
    if existing_tag:
        print(f"[WARN] Git tag '{tag}' already exists locally.")
    if not (args.allow_dirty or dry) and (capture(["git", "status", "--porcelain"]) or "").strip():
        raise ScriptError("Working tree is not clean. Commit or stash first (or use --dry-run / --allow-dirty).")
    has_entry = CHANGELOG.is_file() and re.search(
        rf"^## \[{re.escape(version)}\]", CHANGELOG.read_text(encoding="utf-8-sig"), re.MULTILINE
    ) is not None
    if not has_entry:
        print(f"[WARN] CHANGELOG.md has no '## [{version}]' section; release notes fall back to the changeNote.")

    manifest = read_json(MANIFEST)
    workshop = read_json(WORKSHOP_JSON)
    if dry:
        print(f"[DRY-RUN] Would bump the manifest version: {manifest['version']} -> {version}")
        if touch_workshop:
            print(f"[DRY-RUN] Would set visibility: {workshop['visibility']} -> {visibility}")
            if args.change_note:
                print(f"[DRY-RUN] Would set changeNote -> {args.change_note}")
    else:
        print(f"Manifest version: {manifest['version']} -> {version}")
        manifest["version"] = version
        write_json(MANIFEST, manifest)
        if touch_workshop:
            print(f"Workshop visibility: {visibility}")
            workshop["visibility"] = visibility
            if args.change_note:
                workshop["changeNote"] = args.change_note
            write_json(WORKSHOP_JSON, workshop)

    if not existing_tag:
        if dry:
            print(f"[DRY-RUN] Would commit the version bump and create the annotated tag '{tag}'")
        else:
            commit_and_tag(tag, args.change_note, has_entry)

    if not args.push:
        print(f"Next step: git push origin HEAD && git push origin {tag}")
    elif dry:
        print(f"[DRY-RUN] Would run: git push origin HEAD && git push origin {tag}")
    else:
        run(["git", "push", "origin", "HEAD"])
        run(["git", "push", "origin", tag])

    if args.package_upload or upload:
        package_args = ["--dtype", args.dtype, *(["--debug"] if args.debug else [])]
        if dry:
            print(f"[DRY-RUN] Would run package_player_mod.py {' '.join(package_args)}")
        else:
            package_player_mod.main(package_args)

    if args.package_upload:
        archive = REPO_ROOT / f"dist/Sts2AiAutoPlay-{tag}.zip"
        if dry:
            print(f"[DRY-RUN] Would zip dist/Sts2AiAutoPlay -> {archive} and upload it to GitHub Release '{tag}'")
        else:
            make_zip(package_player_mod.DEFAULT_OUT_DIR, archive)
            ready = wait_for_release(tag) if args.push else capture(["gh", "release", "view", tag]) is not None
            if ready:
                run(["gh", "release", "upload", tag, archive, "--clobber"])
                print(f"Uploaded {archive.name} to GitHub Release '{tag}'.")
            else:
                print(f"[INFO] GitHub Release '{tag}' does not exist yet. After pushing the tag run:")
                print(f'  gh release upload {tag} "{archive}" --clobber')

    if upload:
        if dry:
            print(f"[DRY-RUN] Would run: ModUploader.exe upload -w {WORKSHOP_DIR}")
        else:
            # Packaging keeps an existing workspace workshop.json, so refresh it from the source.
            staged = read_json(WORKSHOP_DIR / "workshop.json")
            staged.update(title=workshop["title"], visibility=visibility,
                          changeNote=versioned_change_note(version, workshop["changeNote"]))
            write_json(WORKSHOP_DIR / "workshop.json", staged)
            upload_workshop(uploader, WORKSHOP_DIR)
            print("Workshop upload completed.")

    if sync_i18n:
        if dry:
            print("[DRY-RUN] Would run sync_workshop_i18n.py")
        else:
            sync_workshop_i18n.main(["--change-note", args.change_note] if args.change_note else [])


if __name__ == "__main__":
    run_script(main)
