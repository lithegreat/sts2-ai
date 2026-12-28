#!/usr/bin/env python3
"""Verify cross-mod compatibility invariants between Sts2AiAutoPlay (host) and Sts2AiTeammate (add-on).

Always validates the host + shared sts2-ai-core contracts (suitable for single-repo CI).
When a sibling ``sts2-ai-teammate`` checkout is present (or passed via ``--teammate-repo``),
also validates manifest version constraints, zero-duplicate-DLL ``Private="false"`` references,
co-install hook hygiene, submodule alignment, and (with ``--build``) joint compilation + PE audit
of both mods against this repository's ``third_party/sts2-ai-core``.
"""
from __future__ import annotations

import argparse
import re
import shutil
import tempfile
import xml.etree.ElementTree as ET
from pathlib import Path
from typing import Any

from release_common import REPO_ROOT, ScriptError, capture, read_json, run, run_script

CORE_ROOT = REPO_ROOT / "third_party/sts2-ai-core"
AUTOPLAY_DIR = REPO_ROOT / "src/Sts2Rl.PlayerMod"
AUTOPLAY_MANIFEST = AUTOPLAY_DIR / "Sts2AiAutoPlay.json"
AUTOPLAY_CSPROJ = AUTOPLAY_DIR / "Sts2AiAutoPlay.csproj"
AUDIT_PROJECT = CORE_ROOT / "src/Sts2Rl.PeAudit/Sts2Rl.PeAudit.csproj"
REQUIRED_SHARED_DLLS = ("Sts2Rl.Inference.dll", "Sts2Rl.SpireObs.dll")
REQUIRED_SHARED_CSPROJ = ("Sts2Rl.Inference.csproj", "Sts2Rl.SpireObs.csproj")
SEMVER_RE = re.compile(r"^(\d+)\.(\d+)\.(\d+)(?:-([0-9A-Za-z.-]+))?$")


def parse_semver(version: str) -> tuple[int, int, int, int, str]:
    """Return a sortable SemVer key where stable releases sort above pre-releases of the same core version."""
    m = SEMVER_RE.fullmatch(version.strip())
    if not m:
        raise ValueError(f"Invalid SemVer: {version!r}")
    major, minor, patch = int(m.group(1)), int(m.group(2)), int(m.group(3))
    pre = m.group(4) or ""
    return (major, minor, patch, 0 if pre else 1, pre)


def semver_gte(actual: str, minimum: str) -> bool:
    return parse_semver(actual) >= parse_semver(minimum)


def _strip_ns(tag: str) -> str:
    return tag.rsplit("}", 1)[-1]


def parse_project_references(csproj_path: Path) -> list[tuple[str, bool]]:
    """Return ``[(include_path, is_private), ...]`` for all ``<ProjectReference>`` items."""
    root = ET.fromstring(csproj_path.read_text(encoding="utf-8-sig"))
    refs: list[tuple[str, bool]] = []
    for elem in root.iter():
        if _strip_ns(elem.tag) != "ProjectReference":
            continue
        inc = (elem.attrib.get("Include") or "").replace("\\", "/")
        private_val = True
        for child in elem:
            if _strip_ns(child.tag) == "Private" and (child.text or "").strip().lower() == "false":
                private_val = False
        refs.append((inc, private_val))
    return refs


def check_host_contracts(repo_root: Path = REPO_ROOT) -> list[str]:
    """Validate Sts2AiAutoPlay + sts2-ai-core cross-mod host contracts."""
    issues: list[str] = []
    core = repo_root / "third_party/sts2-ai-core"
    mod_dir = repo_root / "src/Sts2Rl.PlayerMod"
    manifest_path = mod_dir / "Sts2AiAutoPlay.json"
    csproj_path = mod_dir / "Sts2AiAutoPlay.csproj"

    manifest = read_json(manifest_path)
    if manifest.get("id") != "Sts2AiAutoPlay":
        issues.append(f"{manifest_path.name}: expected id='Sts2AiAutoPlay', got {manifest.get('id')!r}")
    try:
        parse_semver(str(manifest.get("version", "")))
    except ValueError as exc:
        issues.append(f"{manifest_path.name}: {exc}")
    if manifest.get("has_dll") is not True:
        issues.append(f"{manifest_path.name}: has_dll must be true")
    extra_dlls = set(manifest.get("extra_dlls") or [])
    for dll in REQUIRED_SHARED_DLLS:
        if dll not in extra_dlls:
            issues.append(f"{manifest_path.name}: extra_dlls must include {dll!r} for add-on mods")

    refs = parse_project_references(csproj_path)
    for req in REQUIRED_SHARED_CSPROJ:
        matched = [is_priv for inc, is_priv in refs if inc.endswith(req)]
        if not matched:
            issues.append(f"{csproj_path.name}: missing ProjectReference to {req}")
        elif not any(matched):
            issues.append(f"{csproj_path.name}: host mod must copy {req} (Private must not be false)")

    core_checks = [
        (core / "src/Sts2Rl.Inference/CoreApiVersion.cs", ("class CoreApiVersion", "bool Supports(")),
        (core / "src/Sts2Rl.Inference/SpireNet/SharedSnmModelCache.cs", ("class SharedSnmModelCache", "TryPeekHeader(", "TryGetOrStartLoad(")),
        (core / "src/Sts2Rl.SpireObs/Ui/HudExtensionRegistry.cs", ("interface IHostHudExtension", "class HudExtensionRegistry", "OnHostCompactChanged(")),
        (core / "src/Sts2Rl.SpireObs/Support/SpireAdvisorShims.cs", ("EnsureObsHooksInstalled(", "RegisterRunContextProvider(", "ResolveRunContext(")),
        (core / "src/Sts2Rl.SpireObs/Shim/RunContext.cs", ("ConditionalWeakTable<RunState, DrawPileKnowledge>",)),
    ]
    for path, tokens in core_checks:
        if not path.is_file():
            issues.append(f"Missing shared core contract file: {path.relative_to(repo_root).as_posix()}")
            continue
        text = path.read_text(encoding="utf-8")
        for token in tokens:
            if token not in text:
                issues.append(f"{path.relative_to(repo_root).as_posix()} missing required contract symbol: {token}")

    spirenet_cs = (mod_dir / "PlayerAiMod.SpireNet.cs").read_text(encoding="utf-8")
    if "EnsureObsHooksInstalled(" not in spirenet_cs:
        issues.append("PlayerAiMod.SpireNet.cs must install shared hooks via SpireObsBridge.EnsureObsHooksInstalled()")
    if "RegisterRunContextProvider(" not in spirenet_cs:
        issues.append("PlayerAiMod.SpireNet.cs must register via SpireObsBridge.RegisterRunContextProvider()")
    if re.search(r"RunContextProvider\s*=", spirenet_cs):
        issues.append("PlayerAiMod.SpireNet.cs must not overwrite SpireObsBridge.RunContextProvider directly")
    if "SharedSnmModelCache." not in spirenet_cs:
        issues.append("PlayerAiMod.SpireNet.cs should load models through SharedSnmModelCache for zero-duplication co-install")

    overlay_cs = (mod_dir / "AiModOverlay.cs").read_text(encoding="utf-8")
    for token in ("HudExtensionRegistry.Changed", "HudExtensionRegistry.Snapshot()", "OnHostCompactChanged(", "NotifyExtensionThemeSafe("):
        if token not in overlay_cs:
            issues.append(f"AiModOverlay.cs missing HUD extension contract token: {token}")

    return issues


def check_teammate_repo(
    teammate_root: Path,
    *,
    repo_root: Path = REPO_ROOT,
    strict_submodule: bool = False,
) -> tuple[list[str], list[str]]:
    """Validate a Sts2AiTeammate checkout against Sts2AiAutoPlay; returns ``(errors, warnings)``."""
    errors: list[str] = []
    warnings: list[str] = []

    host_manifest = read_json(repo_root / "src/Sts2Rl.PlayerMod/Sts2AiAutoPlay.json")
    tm_dir = teammate_root / "src/Sts2AiTeammate"
    tm_manifest_path = tm_dir / "Sts2AiTeammate.json"
    tm_csproj_path = tm_dir / "Sts2AiTeammate.csproj"

    if not tm_manifest_path.is_file() or not tm_csproj_path.is_file():
        return [f"Not a valid Sts2AiTeammate checkout: {teammate_root}"], warnings

    tm_manifest = read_json(tm_manifest_path)
    deps: list[dict[str, Any]] = tm_manifest.get("dependencies") or []
    host_dep = next((d for d in deps if isinstance(d, dict) and d.get("id") == "Sts2AiAutoPlay"), None)
    if host_dep is None:
        errors.append("Sts2AiTeammate.json missing dependency entry for 'Sts2AiAutoPlay'")
    else:
        min_ver = str(host_dep.get("min_version", ""))
        host_ver = str(host_manifest.get("version", ""))
        try:
            if not semver_gte(host_ver, min_ver):
                errors.append(
                    f"Version mismatch: Sts2AiTeammate requires Sts2AiAutoPlay>={min_ver}, "
                    f"but host version is {host_ver}"
                )
        except ValueError as exc:
            errors.append(f"Invalid dependency version: {exc}")

    if tm_manifest.get("min_game_version") != host_manifest.get("min_game_version"):
        errors.append(
            f"min_game_version mismatch: AutoPlay={host_manifest.get('min_game_version')!r} vs "
            f"Teammate={tm_manifest.get('min_game_version')!r}"
        )

    tm_extra_dlls = set(tm_manifest.get("extra_dlls") or [])
    dup_dlls = sorted(tm_extra_dlls & set(REQUIRED_SHARED_DLLS))
    if dup_dlls:
        errors.append(f"Sts2AiTeammate.json must not duplicate host extra_dlls: {dup_dlls}")

    refs = parse_project_references(tm_csproj_path)
    for req in REQUIRED_SHARED_CSPROJ:
        matched = [is_priv for inc, is_priv in refs if inc.endswith(req)]
        if not matched:
            errors.append(f"Sts2AiTeammate.csproj missing ProjectReference to {req}")
        elif any(matched):
            errors.append(f"Sts2AiTeammate.csproj must set <Private>false</Private> on {req} to prevent duplicate DLLs")

    combined_cs = "\n".join(p.read_text(encoding="utf-8") for p in sorted(tm_dir.glob("*.cs")))
    if "EnsureObsHooksInstalled(" not in combined_cs:
        errors.append("Sts2AiTeammate must install shared hooks via SpireObsBridge.EnsureObsHooksInstalled()")
    if "RegisterRunContextProvider(" not in combined_cs:
        errors.append("Sts2AiTeammate must register via SpireObsBridge.RegisterRunContextProvider()")
    if re.search(r"RunContextProvider\s*=", combined_cs):
        errors.append("Sts2AiTeammate must not overwrite SpireObsBridge.RunContextProvider directly")
    if "HudExtensionRegistry.Register(" not in combined_cs:
        errors.append("Sts2AiTeammate must mount its HUD through HudExtensionRegistry.Register()")

    host_core_sha = (capture(["git", "-C", str(repo_root / "third_party/sts2-ai-core"), "rev-parse", "HEAD"]) or "").strip()
    tm_core_sha = (capture(["git", "-C", str(teammate_root / "third_party/sts2-ai-core"), "rev-parse", "HEAD"]) or "").strip()
    if host_core_sha and tm_core_sha and host_core_sha != tm_core_sha:
        msg = (
            f"sts2-ai-core submodule differs: AutoPlay={host_core_sha[:8]} vs Teammate={tm_core_sha[:8]} "
            "(push sts2-ai-core and bump both submodules before releasing)"
        )
        if strict_submodule:
            errors.append(msg)
        else:
            warnings.append(msg)

    return errors, warnings


def build_and_audit_both(teammate_root: Path, repo_root: Path = REPO_ROOT) -> list[str]:
    """Compile both mods against this repo's sts2-ai-core into isolated temp dirs and run PE audit."""
    issues: list[str] = []
    game_data = repo_root / "runtime/game/data_sts2_windows_x86_64"
    if not (game_data / "sts2.dll").is_file():
        return [f"Missing game assemblies under {game_data}; cannot run --build compatibility verification."]

    publicized_candidates = (
        repo_root / "runtime/publicized",
        teammate_root / "runtime/publicized",
        repo_root / "third_party/spirenet/host/publicized",
    )
    publicized = next((d for d in publicized_candidates if (d / "sts2.dll").is_file()), None)

    core_dir = (repo_root / "third_party/sts2-ai-core").resolve()
    tm_csproj = teammate_root / "src/Sts2AiTeammate/Sts2AiTeammate.csproj"
    host_csproj = repo_root / "src/Sts2Rl.PlayerMod/Sts2AiAutoPlay.csproj"
    audit_csproj = core_dir / "src/Sts2Rl.PeAudit/Sts2Rl.PeAudit.csproj"
    publicizer_csproj = core_dir / "tools/Publicizer/Publicizer.csproj"

    with tempfile.TemporaryDirectory(prefix="sts2_compat_") as tmp:
        tmp_path = Path(tmp)
        tm_out = tmp_path / "Sts2AiTeammate"
        tm_out.mkdir()

        if publicized is None and publicizer_csproj.is_file():
            publicized = tmp_path / "publicized"
            publicized.mkdir()
            run(["dotnet", "run", "--project", publicizer_csproj, "-c", "Release", "--",
                 game_data / "sts2.dll", publicized / "sts2.dll"])

        run(["dotnet", "build", host_csproj, "-c", "Release"])
        tm_cmd = [
            "dotnet", "build", tm_csproj, "-c", "Release",
            f"-p:CoreDir={core_dir}/",
            f"-p:GameDataDir={game_data.resolve()}/",
            f"-p:ModOutputPath={tm_out}/",
        ]
        if publicized is not None and (publicized / "sts2.dll").is_file():
            tm_cmd.append(f"-p:SpirePublicizedDir={publicized.resolve()}/")
        run(tm_cmd)

        leaked = [dll for dll in REQUIRED_SHARED_DLLS if (tm_out / dll).exists()]
        if leaked:
            issues.append(f"Duplicate shared core DLL(s) leaked into Sts2AiTeammate build output: {leaked}")

        for label, out_dir in (("Sts2AiAutoPlay", repo_root / "dist/Sts2AiAutoPlay"), ("Sts2AiTeammate", tm_out)):
            if not (out_dir / f"{label}.dll").is_file():
                issues.append(f"Missing built assembly: {out_dir / f'{label}.dll'}")
                continue
            run(["dotnet", "run", "--project", audit_csproj, "-c", "Release", "--", out_dir])

    return issues


def discover_teammate_repo(explicit: Path | None, repo_root: Path = REPO_ROOT) -> Path | None:
    if explicit is not None:
        return explicit.resolve()
    sibling = repo_root.parent / "sts2-ai-teammate"
    if (sibling / "src/Sts2AiTeammate/Sts2AiTeammate.json").is_file():
        return sibling.resolve()
    return None


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--teammate-repo", type=Path, help="Optional path to a local sts2-ai-teammate checkout.")
    parser.add_argument("--strict-submodule", action="store_true", help="Fail if sts2-ai-core submodule commits differ.")
    parser.add_argument("--build", action="store_true", help="Jointly build both mods against this repo's sts2-ai-core and run PeAudit.")
    args = parser.parse_args(argv)

    errors = check_host_contracts(REPO_ROOT)
    warnings: list[str] = []

    tm_root = discover_teammate_repo(args.teammate_repo, REPO_ROOT)
    if args.teammate_repo is not None and (tm_root is None or not tm_root.is_dir()):
        raise ScriptError(f"Teammate repository not found: {args.teammate_repo}")

    if tm_root is not None:
        tm_errors, tm_warnings = check_teammate_repo(
            tm_root, repo_root=REPO_ROOT, strict_submodule=args.strict_submodule
        )
        errors.extend(tm_errors)
        warnings.extend(tm_warnings)
        if args.build and not errors:
            errors.extend(build_and_audit_both(tm_root, REPO_ROOT))
    elif args.build:
        raise ScriptError("--build requires a local sts2-ai-teammate checkout (pass --teammate-repo <path>).")

    for w in warnings:
        print(f"[WARN] {w}")
    if errors:
        raise ScriptError("Cross-mod compatibility check failed:\n  - " + "\n  - ".join(errors))

    scope = f"AutoPlay + Teammate ({tm_root.name})" if tm_root is not None else "AutoPlay host contracts only"
    extra = " + joint build & PeAudit" if args.build else ""
    print(f"OK: cross-mod compatibility verified ({scope}{extra}).")


if __name__ == "__main__":
    run_script(main)
