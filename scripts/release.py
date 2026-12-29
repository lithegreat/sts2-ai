#!/usr/bin/env python3
"""Check, package, tag, push, and publish to GitHub Releases and the Steam Workshop."""
from __future__ import annotations

import argparse
import json
import re
import shutil
import sys
import time
from pathlib import Path

import package_player_mod
import sync_docs_site
import sync_workshop_i18n
from release_common import (
    IS_WINDOWS, IS_WSL, REPO_ROOT, ScriptError, capture, copy_files, make_zip, model_store, python_env, read_json,
    run, run_script, venv_python, versioned_change_note, windows_path, windows_stage, windows_temp_dir, write_json,
)

sys.path.insert(0, str(REPO_ROOT / "python"))
from sts2_export.model_release import LOCK_FILE, SLOTS, select_models  # noqa: E402

MANIFEST = REPO_ROOT / "src/Sts2Rl.PlayerMod/Sts2AiAutoPlay.json"
WORKSHOP_JSON = REPO_ROOT / "src/Sts2Rl.PlayerMod/workshop/workshop.json"
CHANGELOG = REPO_ROOT / "CHANGELOG.md"
WORKSHOP_DIR = package_player_mod.DEFAULT_WORKSHOP_DIR
UPLOADER_PLACES = (".tools/sts2-mod-uploader", ".tools", "runtime/tools")
RELEASE_WAIT_S = 600
RELEASE_BRANCH = "main"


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


def release_note_problems(version: str) -> list[str]:
    """The CHANGELOG section for this version, and player docs generated from the current CHANGELOG."""
    text = CHANGELOG.read_text(encoding="utf-8-sig")
    problems = []
    if not re.search(rf"^## \[{re.escape(version)}\]", text, re.MULTILINE):
        problems.append(f"CHANGELOG.md has no '## [{version}]' section.")
    elif "-" not in version and version not in [
        entry.version for entry in sync_docs_site.parse_player_changelog(text, max_releases=sys.maxsize)
    ]:
        problems.append(f"The CHANGELOG.md section for {version} has no player-facing 中文 / English notes.")
    return problems + sync_docs_site.sync_docs_site(check_only=True)


def describe_model(entry: dict | None) -> str:
    if not entry:
        return "none"
    record = entry["eval"]
    parties = " ".join(f"{party.upper()} {result['win_rate']:.1%}"
                       for party, result in sorted((record.get("by_party") or {}).items()))
    return (f"{entry['name']}: A{record.get('ascension', '?')} {record['win_rate']:.1%} "
            f"({record['wins']}/{record['games']}, floor {record['mean_floor']:.1f}) {parties}").rstrip()


def choose_models(args: argparse.Namespace) -> tuple[dict, dict]:
    """(locked now, to be shipped). A newer stored model only replaces the lock after confirmation."""
    lock = read_json(LOCK_FILE)
    if args.keep_model:
        return lock, lock
    try:
        chosen = select_models(model_store(), lock, args.model)
    except (OSError, ValueError) as exc:
        problem = f"{exc}\nPass --keep-model to ship the locked models."
        if not args.dry_run:
            raise ScriptError(problem) from None
        print(f"[DRY-RUN] Would stop: {problem}")
        return lock, lock
    changed = [slot for slot in SLOTS if chosen.get(slot) != lock.get(slot)]
    for slot in changed:
        old, new = lock.get(slot), chosen.get(slot)
        print(f"New {slot} model\n  current: {describe_model(old)}\n  new:     {describe_model(new)}")
        if old and new and any(old["eval"].get(key) != new["eval"].get(key) for key in ("ascension", "games")):
            print("  [WARN] Different evaluation panels; the two results are not directly comparable.")
    if changed and not args.model and not args.dry_run:
        try:
            answer = input("Ship the new model(s)? [y/N] ")
        except EOFError:
            answer = ""
        if answer.strip().lower() not in ("y", "yes"):
            raise ScriptError("Stopped. Pass --keep-model to ship the locked models, or --model <name>.")
    return lock, chosen


def model_doc_problems(models: dict) -> list[str]:
    """The Workshop headline in every language has to state the shipped co-op model's win rate."""
    rate = f"{models['coop']['eval']['win_rate']:.1%}"
    workshop = package_player_mod.WORKSHOP_TEMPLATE_DIR
    stale = [
        path.relative_to(REPO_ROOT).as_posix()
        for path in (workshop / "description.txt", *sorted(workshop.glob("i18n/description.*.txt")))
        if not any("COOP.snm" in line and rate in line for line in path.read_text(encoding="utf-8-sig").splitlines())
    ]
    if not stale:
        return []
    return [f"The co-op model's {rate} win rate is missing from {', '.join(stale)}; "
            "update these and the site/docs win-rate pages."]


def verify_models(models: dict) -> None:
    """The model files match the lock and, after a change, the .NET engine reproduces PyTorch on them."""
    package_player_mod.released_coop_models(models)
    run([venv_python(), "-m", "pytest", "-q", "tests/test_spirenet_parity.py", "-k", "locked_coop"],
        cwd=REPO_ROOT / "python", env={**python_env(), "STS2_REQUIRE_PARITY": "1"})


def git_problems() -> list[str]:
    """Releases are cut from a pushed main whose CI run succeeded."""
    branch = (capture(["git", "rev-parse", "--abbrev-ref", "HEAD"]) or "").strip()
    if branch != RELEASE_BRANCH:
        return [f"Releases are cut from '{RELEASE_BRANCH}', not '{branch}'."]
    head = (capture(["git", "rev-parse", "HEAD"]) or "").strip()
    remote = (capture(["git", "ls-remote", "origin", f"refs/heads/{RELEASE_BRANCH}"]) or "").split()
    if not remote or remote[0] != head:
        return [f"HEAD is not origin/{RELEASE_BRANCH}; push or pull first, then let CI run."]
    listed = capture(["gh", "run", "list", "--workflow", "ci.yml", "--commit", head,
                      "--limit", "1", "--json", "status,conclusion"])
    runs = json.loads(listed) if listed else []
    if not runs:
        return ["No CI run found for HEAD (is gh installed and logged in?)."]
    if runs[0]["conclusion"] != "success":
        return [f"CI for HEAD has not succeeded ({runs[0]['conclusion'] or runs[0]['status']})."]
    return []


def commit_and_tag(tag: str, change_note: str) -> None:
    run(["git", "add", "--", MANIFEST, WORKSHOP_JSON, CHANGELOG, LOCK_FILE])
    if (capture(["git", "diff", "--cached", "--name-only"]) or "").strip():
        run(["git", "commit", "-m", f"chore(release): prepare {tag}"])
    message = f"Release {tag}\n\n{change_note}" if change_note else f"Release {tag}"
    run(["git", "tag", "-a", tag, "-m", message])
    print(f"Created annotated tag '{tag}'.")


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--version", help="SemVer, e.g. 0.2.0 or 0.2.0-rc.1 (optional with --workshop-only).")
    parser.add_argument("--change-note", default="")
    parser.add_argument("--push", action="store_true", help="Push the branch and tag (triggers release.yml).")
    parser.add_argument("--workshop-only", action="store_true",
                        help="Only upload the existing Workshop workspace and sync 10-language i18n (no git/tag/GitHub steps).")
    parser.add_argument("--no-package-upload", dest="package_upload", action="store_false",
                        help="Do not zip the mod or upload it to the GitHub Release.")
    parser.add_argument("--workshop", action=argparse.BooleanOptionalAction,
                        help="Upload to the Steam Workshop (default: stable versions only).")
    parser.add_argument("--i18n", action=argparse.BooleanOptionalAction,
                        help="Sync the Workshop titles and descriptions (default: stable versions only).")
    parser.add_argument("--mod-uploader", type=Path)
    model = parser.add_mutually_exclusive_group()
    model.add_argument("--model", action="append",
                       help="Ship this entry of the training repository's model store (repeat for COOP and COOP_2P; "
                            "default: the newest, after confirmation).")
    model.add_argument("--keep-model", action="store_true", help="Ship the models that are already locked.")
    parser.add_argument("--dtype", choices=("int8", "fp16", "fp32"), default="int8")
    parser.add_argument("--debug", action="store_true", help="Publish a build with diagnostic logging.")
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--allow-dirty", action="store_true")
    parser.add_argument("--skip-git-checks", action="store_true",
                        help=f"Release without checking the branch, origin/{RELEASE_BRANCH} and CI.")
    args = parser.parse_args(argv)

    manifest = read_json(MANIFEST)
    workshop = read_json(WORKSHOP_JSON)
    raw_version = args.version or (manifest["version"] if args.workshop_only else None)
    if not raw_version:
        raise ScriptError("--version is required unless --workshop-only is set.")
    version = raw_version.removeprefix("v")
    if not re.fullmatch(r"\d+\.\d+\.\d+(-[0-9A-Za-z.-]+)?", version):
        raise ScriptError(f"Invalid SemVer version '{raw_version}'. Expected 0.2.0 or 0.2.0-rc.1")
    tag = f"v{version}"
    # Pre-releases are GitHub-only unless asked: uploading one makes the single Workshop item friends_only.
    prerelease = "-" in version
    if args.workshop_only:
        upload = True if args.workshop is None else args.workshop
        sync_i18n = True if args.i18n is None else args.i18n
    else:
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
            windows_temp_dir()  # needs Windows interop (cmd.exe on PATH or mounted Windows drive)
        if upload:
            uploader = find_uploader(args.mod_uploader)

    if args.workshop_only:
        if upload:
            if not dry and not (WORKSHOP_DIR / "workshop.json").is_file():
                package_player_mod.main(["--dtype", args.dtype, *(["--debug"] if args.debug else [])])
            if dry:
                print(f"[DRY-RUN] Would run: ModUploader.exe upload -w {WORKSHOP_DIR}")
            else:
                staged = read_json(WORKSHOP_DIR / "workshop.json")
                note = args.change_note or workshop.get("changeNote", "")
                staged.update(title=workshop["title"], visibility=visibility,
                              changeNote=versioned_change_note(version, note))
                write_json(WORKSHOP_DIR / "workshop.json", staged)
                upload_workshop(uploader, WORKSHOP_DIR)
                print("Workshop upload completed.")
        if sync_i18n:
            if dry:
                print("[DRY-RUN] Would run sync_workshop_i18n.py")
            else:
                sync_workshop_i18n.main(["--change-note", args.change_note] if args.change_note else [])
        return

    existing_tag = (capture(["git", "tag", "-l", tag]) or "").strip()
    if existing_tag:
        # Resuming after a failed upload: package exactly the tagged commit again.
        if capture(["git", "rev-list", "-n", "1", tag]) != capture(["git", "rev-parse", "HEAD"]):
            raise ScriptError(f"Tag '{tag}' already exists on another commit; release a new version instead.")
        print(f"[WARN] Git tag '{tag}' already exists on HEAD; resuming that release.")
    if not (args.allow_dirty or dry) and (capture(["git", "status", "--porcelain"]) or "").strip():
        raise ScriptError("Working tree is not clean. Commit or stash first (or use --dry-run / --allow-dirty).")
    if not existing_tag:
        problems = release_note_problems(version)
        if not args.skip_git_checks:
            problems += git_problems()
        if problems and not dry:
            raise ScriptError("Release checks failed:\n  - " + "\n  - ".join(problems))
        for problem in problems:
            print(f"[DRY-RUN] Would stop: {problem}")

    if existing_tag:
        if args.model:
            raise ScriptError(f"Tag '{tag}' already pins its models; release a new version to change them.")
        previous = models = read_json(LOCK_FILE)
    else:
        previous, models = choose_models(args)
        for problem in model_doc_problems(models):
            if not dry:
                raise ScriptError(problem)
            print(f"[DRY-RUN] Would stop: {problem}")

    originals = {path: path.read_bytes() for path in (MANIFEST, WORKSHOP_JSON, LOCK_FILE)}
    if touch_workshop:
        previous_visibility = workshop["visibility"]
        workshop["visibility"] = visibility
        if args.change_note:
            workshop["changeNote"] = args.change_note
    if dry:
        print(f"[DRY-RUN] Would bump the manifest version: {manifest['version']} -> {version}")
        if touch_workshop:
            print(f"[DRY-RUN] Would set visibility: {previous_visibility} -> {visibility}")
            if args.change_note:
                print(f"[DRY-RUN] Would set changeNote -> {args.change_note}")
    elif not existing_tag:
        print(f"Manifest version: {manifest['version']} -> {version}")
        manifest["version"] = version
        write_json(MANIFEST, manifest)
        if touch_workshop:
            print(f"Workshop visibility: {visibility}")
            write_json(WORKSHOP_JSON, workshop)

    # Verify and package before tagging: a failed build must not leave a published tag without its archive.
    package_args = ["--dtype", args.dtype, *(["--debug"] if args.debug else [])]
    packaging = args.package_upload or upload
    if dry:
        if models != previous:
            print(f"[DRY-RUN] Would write {LOCK_FILE.name} and run the parity test on the new model")
        if packaging:
            print(f"[DRY-RUN] Would run package_player_mod.py {' '.join(package_args)}")
    else:
        try:
            if models != previous:
                write_json(LOCK_FILE, models)
                verify_models(models)
            if packaging:
                package_player_mod.main(package_args)
        except BaseException:
            if not existing_tag:
                for path, content in originals.items():
                    path.write_bytes(content)
            raise

    if not existing_tag:
        if dry:
            print(f"[DRY-RUN] Would commit the version bump and create the annotated tag '{tag}'")
        else:
            commit_and_tag(tag, args.change_note)

    if not args.push:
        print(f"Next step: git push origin HEAD && git push origin {tag}")
    elif dry:
        print(f"[DRY-RUN] Would run: git push origin HEAD && git push origin {tag}")
    else:
        run(["git", "push", "origin", "HEAD"])
        run(["git", "push", "origin", tag])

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
