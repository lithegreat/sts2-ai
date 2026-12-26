#!/usr/bin/env python3
"""Check upstream SpireNet and publish qualified co-op models as a GitHub Release."""
from __future__ import annotations

import argparse
import datetime as dt
import hashlib
import json

import package_player_mod
from release_common import (
    REPO_ROOT, ScriptError, capture, data_path, make_zip, python_env, read_json, run, run_script, venv_python,
    write_json,
)

UPSTREAM_FILE = REPO_ROOT / "schemas/spirenet/upstream_release.json"
ADVISOR_SYNC_FILE = REPO_ROOT / "schemas/spirenet/spire_advisor_sync.json"
STATE_FILE = REPO_ROOT / "artifacts/release_state.json"
LOG_DIR = REPO_ROOT / "artifacts/logs"


def log(message: str) -> None:
    line = f"[{dt.datetime.now():%Y-%m-%d %H:%M:%S}] {message}"
    print(line)
    LOG_DIR.mkdir(parents=True, exist_ok=True)
    with (LOG_DIR / "weekly_release.log").open("a", encoding="utf-8") as handle:
        handle.write(line + "\n")


def check_upstream(upstream: dict) -> tuple[str, str]:
    """(integrated tag, latest upstream tag or "")."""
    integrated = str(upstream.get("integrated_tag", "v2.1"))
    repository = upstream.get("repository", "YuuLuo/spirenet")
    raw = capture(["gh", "api", f"repos/{repository}/releases/latest"])
    if not raw:
        log(f"[WARN] Could not query gh api repos/{repository}/releases/latest")
        return integrated, ""
    release = json.loads(raw)
    latest = str(release.get("tag_name", ""))
    if latest != integrated:
        log(f"[NEW SPIRENET MODEL] {repository} latest={latest} (integrated={integrated}) :: {release.get('name')}")
    else:
        log(f"SpireNet upstream is up to date ({integrated}).")
    return integrated, latest


def report_upstream(upstream: dict, *, dry_run: bool) -> None:
    """For CI: fail when upstream cannot be queried, and open one issue per new upstream release."""
    integrated, latest = check_upstream(upstream)
    if not latest:
        raise ScriptError("Could not query the latest upstream SpireNet release")
    if latest == integrated:
        return
    title = f"Upstream SpireNet {latest} is available"
    listed = capture(["gh", "issue", "list", "--state", "all", "--limit", "200", "--json", "title"])
    if listed is None:
        raise ScriptError("Could not list GitHub issues")
    if any(issue["title"] == title for issue in json.loads(listed)):
        log(f"An issue for {latest} already exists.")
        return
    repository = upstream.get("repository", "YuuLuo/spirenet")
    body = (f"Integrated: `{integrated}`. Latest: [`{latest}`](https://github.com/{repository}/releases/tag/{latest}).\n\n"
            "Port it following `schemas/spirenet/upstream_release.json` and verify with `test_spirenet_parity.py`.")
    if dry_run:
        log(f"[DRY-RUN] Would open issue: {title}")
    else:
        run(["gh", "issue", "create", "--title", title, "--body", body])


def check_advisor_upstream(advisor: dict) -> tuple[str, str, str, str]:
    """(integrated_tag, latest_tag, integrated_commit, latest_commit)."""
    integrated_tag = str(advisor.get("integrated_tag", ""))
    integrated_commit = str(advisor.get("integrated_commit", ""))
    repository = advisor.get("repository", "YuuLuo/spire-advisor")

    latest_tag = ""
    raw_rel = capture(["gh", "api", f"repos/{repository}/releases/latest"])
    if raw_rel:
        latest_tag = str(json.loads(raw_rel).get("tag_name", ""))
    else:
        log(f"[WARN] Could not query gh api repos/{repository}/releases/latest")

    latest_commit = ""
    raw_commit = capture(["gh", "api", f"repos/{repository}/commits/main"])
    if raw_commit:
        latest_commit = str(json.loads(raw_commit).get("sha", ""))
    else:
        log(f"[WARN] Could not query gh api repos/{repository}/commits/main")

    if latest_tag and latest_tag != integrated_tag:
        log(f"[NEW SPIRE-ADVISOR RELEASE] {repository} latest={latest_tag} (integrated={integrated_tag})")
    elif latest_commit and integrated_commit and latest_commit != integrated_commit:
        log(f"[NEW SPIRE-ADVISOR COMMIT] {repository} main={latest_commit[:10]} (integrated={integrated_commit[:10]})")
    elif latest_tag:
        log(f"spire-advisor upstream is up to date ({integrated_tag} @ {integrated_commit[:10]}).")
    return integrated_tag, latest_tag, integrated_commit, latest_commit


def report_advisor_upstream(advisor: dict, *, dry_run: bool) -> None:
    """For CI: open one deduplicated issue when YuuLuo/spire-advisor publishes a new release or main commits."""
    if not advisor:
        return
    integrated_tag, latest_tag, integrated_commit, latest_commit = check_advisor_upstream(advisor)
    if not latest_tag or not latest_commit:
        raise ScriptError("Could not query latest upstream spire-advisor release/commit")

    repository = advisor.get("repository", "YuuLuo/spire-advisor")
    if latest_tag != integrated_tag:
        title = f"Upstream spire-advisor {latest_tag} is available"
        listed = capture(["gh", "issue", "list", "--state", "all", "--limit", "200", "--json", "title"])
        if listed is None:
            raise ScriptError("Could not list GitHub issues")
        if any(issue["title"] == title for issue in json.loads(listed)):
            log(f"An issue for spire-advisor {latest_tag} already exists.")
            return
        body = (
            f"Integrated: `{integrated_tag}` (`{integrated_commit[:10]}`). "
            f"Latest: [`{latest_tag}`](https://github.com/{repository}/releases/tag/{latest_tag}) (`{latest_commit[:10]}`).\n\n"
            "Sync workflow:\n"
            f"1. `python scripts/sync_spire_advisor.py --update --ref {latest_tag}`\n"
            "2. `python scripts/sync_spire_advisor.py --diff` (review any changed tracked overrides)\n"
            "3. `python scripts/sync_spire_advisor.py --ack`\n"
            "4. Verify with `pytest tests/test_ux_guard_sync.py` and `python scripts/package_player_mod.py`."
        )
    elif integrated_commit and latest_commit != integrated_commit:
        prefix = "Upstream spire-advisor has new commits since "
        listed = capture(["gh", "issue", "list", "--state", "open", "--limit", "200", "--json", "title"])
        if listed is None:
            raise ScriptError("Could not list open GitHub issues")
        if any(issue["title"].startswith(prefix) for issue in json.loads(listed)):
            log("An open issue tracking newer spire-advisor main commits already exists.")
            return
        title = f"{prefix}{integrated_tag} ({latest_commit[:8]})"
        body = (
            f"Integrated: `{integrated_tag}` (`{integrated_commit[:10]}`). "
            f"Upstream `main` HEAD: [`{latest_commit[:10]}`](https://github.com/{repository}/compare/{integrated_commit[:10]}...{latest_commit[:10]}).\n\n"
            "Run `python scripts/sync_spire_advisor.py --update` and `python scripts/sync_spire_advisor.py --diff` "
            "to inspect whether any bug fixes or encoder changes should be synced."
        )
    else:
        return

    if dry_run:
        log(f"[DRY-RUN] Would open issue: {title}")
    else:
        run(["gh", "issue", "create", "--title", title, "--body", body])


def sha256(path: str) -> str:
    with open(path, "rb") as handle:
        return hashlib.file_digest(handle, "sha256").hexdigest()


def summary(record: dict) -> str:
    return (f"{record['win_rate']:.1%} ({record['wins']}/{record['games']}, avg F{record['mean_floor']:.1f}, "
            f"u={record['updates']})")


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--force", action="store_true")
    parser.add_argument("--skip-github-release", action="store_true")
    parser.add_argument("--upstream-only", action="store_true",
                        help="Only check upstream and open an issue for a new release (used by GitHub Actions).")
    parser.add_argument("--min-coop-4p-wr", type=float, default=0.50)
    parser.add_argument("--min-coop-2p-wr", type=float, default=0.45)
    args = parser.parse_args(argv)

    upstream = read_json(UPSTREAM_FILE) if UPSTREAM_FILE.is_file() else {}
    advisor = read_json(ADVISOR_SYNC_FILE) if ADVISOR_SYNC_FILE.is_file() else {}
    if args.upstream_only:
        report_upstream(upstream, dry_run=args.dry_run)
        report_advisor_upstream(advisor, dry_run=args.dry_run)
        return

    log("=== SpireNet & Co-op Release Check ===")
    integrated, latest = check_upstream(upstream)
    if advisor:
        check_advisor_upstream(advisor)

    # The co-op checkpoints packaging will ship, with their own blind-eval records.
    output = capture(
        [venv_python(), "-m", "sts2_rl.coop_gate", "--run-root", data_path("artifacts/runs"),
         "--weights-dir", data_path("third_party/spirenet-universal/weights")],
        env=python_env(),
    )
    if output is None:
        raise ScriptError("sts2_rl.coop_gate failed (run it by hand to see why)")
    gate = json.loads(output)
    if "error" in gate:
        raise ScriptError(gate["error"])
    for note in gate["notes"]:
        log(f"[WARN] {note}")
    hashes: dict[str, str] = {}
    ready: dict[str, bool] = {}
    previous = read_json(STATE_FILE) if STATE_FILE.is_file() else {}
    for slot, key, minimum, label in (
        ("coop", "coop_4p_sha256", args.min_coop_4p_wr, "Co-op 4P/mixed best"),
        ("coop_2p", "coop_2p_sha256", args.min_coop_2p_wr, "Co-op 2P best"),
    ):
        record = gate.get(slot)
        hashes[key] = sha256(record["checkpoint"]) if record else ""
        ready[slot] = bool(record) and hashes[key] != previous.get(key, "") and record["win_rate"] >= minimum
        if record:
            log(f"{label}: {summary(record)}, hash={hashes[key][:12]}")

    if not args.force and not any(ready.values()):
        log("No new qualified co-op model to release (use --force to release anyway).")
        return

    stamp = f"{dt.datetime.now():%Y%m%d-%H%M}"
    tag = f"coop-models-{stamp}"
    archive = REPO_ROOT / f"dist/Sts2AiAutoPlay-{tag}.zip"
    if args.dry_run:
        log(f"[DRY-RUN] Would package -> {archive} and create GitHub Release '{tag}' "
            f"(new4p={ready['coop']}, new2p={ready['coop_2p']}, skipGH={args.skip_github_release}).")
        return

    log("Packaging Sts2AiAutoPlay with the latest co-op models...")
    package_player_mod.main([])
    make_zip(package_player_mod.DEFAULT_OUT_DIR, archive)

    if not args.skip_github_release:
        status = f"(newer available: **{latest}**, pending parity port)" if latest not in ("", integrated) else "(up to date)"
        notes = [f"Co-op model release ({stamp}).", "", "### Model Summary",
                 f"- Upstream SpireNet integrated: **{integrated}** {status}"]
        for slot, label in (("coop", "COOP.snm (3P/4P A10 blind best)"), ("coop_2p", "COOP_2P.snm (2P A10 blind best)")):
            if gate.get(slot):
                notes.append(f"- **{label}**: {summary(gate[slot])}")
        notes_file = LOG_DIR / f"release_notes_{tag}.md"
        notes_file.write_text("\n".join(notes) + "\n", encoding="utf-8")
        run(["gh", "release", "create", tag, archive, "--title", f"Sts2AiAutoPlay Co-op Models ({stamp})",
             "--notes-file", notes_file])
        log(f"Published GitHub Release: {tag}")

    write_json(STATE_FILE, {
        "last_release_tag": tag,
        "released_at": dt.datetime.now(dt.timezone.utc).isoformat(),
        **hashes,
        "upstream_integrated_tag": integrated,
        "upstream_latest_seen_tag": latest,
    })
    log(f"Updated release state: {STATE_FILE}")


if __name__ == "__main__":
    run_script(main)
