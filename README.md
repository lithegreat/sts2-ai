**English** | [简体中文](./README.zh-CN.md)

# STS2 Deep RL (`sts2-rl`)

[![Steam Workshop Subscribers](https://img.shields.io/steam/subscriptions/3858623880?style=flat-square&logo=steam&label=subscribers)](https://steamcommunity.com/sharedfiles/filedetails/?id=3858623880)
[![Steam Workshop Favorites](https://img.shields.io/steam/favorites/3858623880?style=flat-square&logo=steam&label=favorites)](https://steamcommunity.com/sharedfiles/filedetails/?id=3858623880)
[![Steam Workshop Views](https://img.shields.io/steam/views/3858623880?style=flat-square&logo=steam&label=views)](https://steamcommunity.com/sharedfiles/filedetails/?id=3858623880)

**SpireNet solo inference + multiplayer co-op deep RL fine-tuning pipeline** and zero-dependency in-game AI advisor / auto-play mod (`Sts2AiAutoPlay`) for **Slay the Spire 2**.

> **Architecture**: Solo mode runs **SpireNet specialist models for all 6 characters (`.snm`)** via pure .NET 9 SIMD inference. Multiplayer co-op fine-tunes **SpireNet 19M** with the `third_party/spirenet` async PPO stack for **2P / 3P / 4P A10**, exporting `COOP.snm` / `COOP_2P.snm` for out-of-the-box use in the player mod.

## Key Features

- **Strict POMDP Fair Observations**: Extracts only UI-visible whitelisted state via `Sts2Rl.SpireObs` (current hand, HP, enemy intents, public pile multisets, map, and visible multiplayer teammate states/votes). Never reads RNG, draw-pile order, unrevealed events, or future rewards.
- **Solo Out of the Box (6 SpireNet Specialists)**: Pure .NET 9 SIMD inference engine (`Sts2Rl.Inference/SpireNet/`) loads compact int8/FP16 `.snm` exports of the MIT-licensed SpireNet `v2.2` checkpoints (91.83% aggregate A10: Defect 95.6% / Silent 94.3% / Regent 93.4% / Necrobinder 92.1% / Ironclad 91.9% / Fool 83.7%) locally in milliseconds with no Python, PyTorch, or CUDA required.
- **SpireNet Multiplayer Co-op Fine-Tuning & Autopilot Pipeline**: Reuses the `third_party/spirenet` async PPO stack (`spirenet_coop_finetune.py`) for 2P / 3P / 4P all-6-role A10 fine-tuning (`lite`, `full`, dedicated 2P `full_2p`, and 64-environment WSL `full_2p_wsl` profiles) with Named Pipe / stdio throughput and dual CUDA Graphs. The WSL profile is tuned for a 28 GB WSL memory cap. Paired with `spirenet_coop_autopilot.py` (`--party-mode {mixed,2p,4p}`, 4-stage adaptive curriculum hot updates, blind subprocess evaluation on strictly isolated seed domain `[0x80000000, 0xFFFFFFFF]`, and gated `COOP.snm` / `COOP_2P.snm` deployment), `eval_coop_vs_specialists.py` (paired 6-specialist baseline), `spirenet_tb_bridge.py` (lightweight TensorBoard bridge), and `steam_presence.py` (Steam rich presence during training). See [docs/SPIRENET_COOP.md](./docs/SPIRENET_COOP.md).
- **Zero-Dependency Player Mod (`Sts2AiAutoPlay`)**: Ships only 3 pure managed .NET 9 DLLs (`Sts2AiAutoPlay.dll`, `Sts2Rl.Inference.dll`, `Sts2Rl.SpireObs.dll`), verified against Steam Workshop PE metadata rules 1–5. Solo mode auto-loads `models\<CHARACTER>.snm`; multiplayer routes `models\COOP_2P.snm` → `models\COOP.snm` → specialist `.snm` by party size. Features a draggable adaptive HUD in 10 languages (follows the game language) with persisted position/opacity, segmented mode switcher, KPI cards, clickable Top-5 recommendations with probability bars, local-seat-only floating badges, solo/co-op save/load resilience (`SaveLoadGuard`), non-combat loop protection (`SpireNetCycleGuard`), and co-op turn-yield coordination (`CoopYieldGuard`). Cards outside the model vocabulary (new game cards or other mods) trigger a HUD warning.
- **Upstream Tracking & Releases**: A weekly GitHub Actions job checks `YuuLuo/spirenet` against `schemas/spirenet/upstream_release.json`; `v*` tags trigger release CI/CD, and co-op model packs are published by running `scripts/check_spirenet_and_release.py` locally.

## Project Structure

```text
.
├── src/
│   ├── Sts2Rl.Inference/      # Pure .NET 9 SIMD SpireNet (.snm) inference engine & player guards (SpireNetCycleGuard / CoopYieldGuard / SaveLoadGuard / CharacterModelResolver / HudPreferences)
│   ├── Sts2Rl.SpireObs/       # MIT-licensed SpireHost.Obs fair observation encoder & live UI scanner/executor (solo + co-op teammate state/votes & local badge filtering, zero System.IO/Win32)
│   ├── Sts2Rl.PlayerMod/      # Player mod (Sts2AiAutoPlay: draggable multilingual HUD, hotkeys, Advisor/AutoPlay scheduler, Steam Workshop assets)
│   ├── Sts2Rl.WorkshopI18n/   # Steamworks ISteamUGC multi-language Workshop description sync tool
│   └── Sts2Rl.PeAudit/        # Workshop rules 1–5 PE metadata audit used by packaging
├── python/
│   ├── sts2_rl/               # SpireNet .snm exporter, co-op fine-tuning/autopilot, 6-specialist paired eval, training A/B, TensorBoard bridge, Steam presence & seed-domain isolation
│   └── tests/                 # Python unit tests (seed isolation, PyTorch <-> pure .NET 9 parity tests)
├── tests/
│   └── Sts2Rl.Tests/          # C# unit tests & --infer-snm cross-runtime parity runner
├── schemas/
│   ├── seed_domains_v1.json   # Physical isolation contract for training vs. evaluation seed domains
│   └── spirenet/              # SpireNet vocabulary, fair English localization table & upstream release tracker
├── third_party/
│   └── spirenet/              # MIT-licensed SpireHost headless host & spire.train async PPO stack
├── scripts/
│   ├── package_player_mod.py  # Build mod, export solo/co-op .snm models, create installer & run Workshop PE self-audit
│   ├── release.py             # SemVer bump, sync Workshop changeNote, create v* tag, push, package/upload ZIP & optional Workshop publish
│   ├── check_spirenet_and_release.py # Upstream SpireNet check (run weekly by GitHub Actions) & manual co-op model release
│   ├── sync_workshop_i18n.py  # Sync 10-language Workshop titles & descriptions via Steam API
│   └── release_common.py      # Shared paths, process and Windows/WSL helpers
├── .github/workflows/
│   ├── ci.yml                 # main push/PR CI: pure .NET 9 tests, seed-domain tests & manifest validation
│   ├── release.yml            # v* tag-triggered version check, tests & bilingual GitHub Release publishing
│   └── upstream-check.yml     # Weekly SpireNet upstream check (opens an issue for a new release)
├── CHANGELOG.md               # Unified changelog with player-friendly EN/ZH Steam Workshop comment blocks & dev notes
└── docs/
    ├── GUIDE.md               # Player & developer quickstart guide
    └── SPIRENET_COOP.md       # SpireNet 19M multiplayer co-op fine-tuning, autopilot & benchmark guide
```

## Requirements

- **OS**: Windows 11 or WSL2; packaging and release scripts are cross-platform Python (Steam Workshop upload needs Windows, which WSL calls automatically)
- **.NET SDK**: `9.0.321` (pinned by `global.json`)
- **Python**: `3.12` (`.venv` recommended; required only for training/exporting models, not for playing the mod)
- **GPU / PyTorch**: CUDA-capable NVIDIA GPU (e.g., `torch` from `cu128` index; required only for co-op fine-tuning)
- **Game**: Local Steam installation of *Slay the Spire 2* on the `public-beta` branch, `v0.115.0` or later (the default branch is not supported; the mod relies on the manifest's `extra_dlls` and on `ModStorage`, both added in `v0.115.0`)

## Quick Start

### 1. Set Up Python Environment (Dev / Co-op Training / Model Export Only)

```powershell
py -3.12 -m venv .venv
$env:PYTHONUTF8 = "1"
$env:PYTHONIOENCODING = "utf-8"
& .\.venv\Scripts\python.exe -m pip install --upgrade pip
& .\.venv\Scripts\python.exe -m pip install torch --index-url https://download.pytorch.org/whl/cu128
& .\.venv\Scripts\python.exe -m pip install numpy pytest tensorboard
```

### 2. Run Tests

```bash
# Activate .venv first; on Windows also set PYTHONUTF8=1
# Python tests (seed-domain isolation + PyTorch <-> pure .NET 9 SIMD parity across all 6 solo roles & co-op)
cd python && python -m pytest -q && cd ..

# C# unit tests
dotnet run --project tests/Sts2Rl.Tests/Sts2Rl.Tests.csproj --configuration Release
```

### 3. Package the Player Mod (`Sts2AiAutoPlay`)

```bash
python scripts/package_player_mod.py
# Or specify custom solo / co-op checkpoints:
python scripts/package_player_mod.py --spirenet-dir .tools/spirenet-weights/v2.2 --coop-checkpoint <path/to/best_coop_4p_a10.pt>
```

### Versioning & Tag-Triggered CI/CD Release

The repository uses a dual-track tag convention:
- **Mod feature/code releases (SemVer)**: Use `vX.Y.Z` tags matching `version` in [Sts2AiAutoPlay.json](./src/Sts2Rl.PlayerMod/Sts2AiAutoPlay.json). Pushing a `v*` tag triggers [release.yml](./.github/workflows/release.yml) to verify version parity, run pure .NET 9 and seed-domain tests, and publish a GitHub Release using [CHANGELOG.md](./CHANGELOG.md) (including a plain-language bilingual summary ready to paste into Steam Workshop comments).
- **Co-op model drops** (manual): `coop-models-YYYYMMDD-HHmm` tags via [check_spirenet_and_release.py](./scripts/check_spirenet_and_release.py).

```bash
# Preview version bump without modifying files or pushing
python scripts/release.py --version 0.2.0 --dry-run

# Bump version, sync Workshop changeNote, tag, push (triggers GitHub Release CI), package/upload the full Mod ZIP, upload to Steam Workshop, and sync 10-language descriptions (all enabled by default; pass --no-package-upload / --no-workshop / --no-i18n to skip)
python scripts/release.py --version 0.2.0 --change-note "中文摘要 / English summary" --push
# ModUploader.exe is auto-detected from PATH or .tools/sts2-mod-uploader/; override with --mod-uploader if needed
```

> Note: Because `sts2.dll`, `GodotSharp.dll`, and local model weights are not committed to Git, GitHub-hosted runners ([ci.yml](./.github/workflows/ci.yml) / [release.yml](./.github/workflows/release.yml)) run pure .NET 9 inference tests, seed-domain tests, manifest checks, and release note publishing. The complete installable Mod ZIP is uploaded locally by `scripts/release.py`. For a standalone command guide covering **local-only packaging**, **GitHub-only release**, and **Steam Workshop-only upload**, see [docs/RELEASE.md](./docs/RELEASE.md).

Build outputs are written to two locations:
- Local one-click installer: `dist\Sts2AiAutoPlay\` (run `Install_Sts2AiAutoPlay.bat` to install into the game directory)
- Clean Steam Workshop workspace: `dist\Sts2AiAutoPlay_Workshop\` (passes PE rules 1–5 self-audit; upload with `ModUploader.exe upload -w dist\Sts2AiAutoPlay_Workshop` and check with `ModUploader.exe status -w dist\Sts2AiAutoPlay_Workshop`)
- Multi-language Workshop sync: 10 Steam languages included in [workshop/i18n/](src/Sts2Rl.PlayerMod/workshop/i18n/); after uploading the main package, run `python scripts/sync_workshop_i18n.py` (supports `--dry-run` and `--languages schinese,english`)

In-game hotkeys & HUD controls:
- `F7`: Execute 1 best AI action immediately (also clickable via `Step [F7]` or any item in the Top-5 list)
- `F8`: Cycle mode (`OFF` / `ADVISOR` / `AUTO COMBAT` / `AUTO FULL RUN`, or click the segmented bar at the top of the HUD; clicking the mode label in the title bar also cycles, right-click reverses)
- `F9`: Cycle auto-play speed (`0.10s` / `0.25s` / `0.45s` / `0.80s` / `1.50s` / `2.50s`; left/right-click the speed button to step forward/back, persisted automatically)
- `F10`: Collapse / expand the AI HUD panel (drag the header to reposition and auto-save via `ModStorage`, double-click header to reset; includes opacity toggle, `Tags` floating badge switch and a `Mini` compact mode that shows only the top recommended move; safety guards are always on)
- Automatic model routing: solo loads `models\<CHARACTER>.snm` (6 SpireNet specialists); multiplayer routes `models\COOP_2P.snm` → `models\COOP.snm` → specialist `.snm` (encoding teammate visible hands/piles/status/votes from the `TEAM` perspective while controlling only the local seat and filtering badges to local actions)

### 4. Launch Multiplayer Co-op Fine-Tuning (Co-op RL)

See [docs/SPIRENET_COOP.md](./docs/SPIRENET_COOP.md) for details:

```bash
# Run from python/ with .venv activated
cd python

# Mixed 2P / 3P / 4P A10 autopilot fine-tuning (produces COOP.snm)
python -m sts2_rl.spirenet_coop_autopilot --run-name spirenet_coop_a10_all6 --profile full

# Dedicated 2P A10 autopilot fine-tuning (produces COOP_2P.snm)
python -m sts2_rl.spirenet_coop_autopilot --run-name spirenet_coop_2p_a10_all6 --profile full_2p --party-mode 2p
```

## Credits & Open-Source Attribution

- **SpireNet & spire-advisor (`YuuLuo`, MIT License)**: The `.snm` model architecture, 6-character specialist pretrained weights, `Sts2Rl.SpireObs` fair observation encoder, and `third_party/spirenet` headless training host are derived from [YuuLuo/spirenet](https://github.com/YuuLuo/spirenet) and [YuuLuo/spire-advisor](https://github.com/YuuLuo/spire-advisor) (MIT License, Copyright (c) 2026 YuuLuo). See [THIRD_PARTY_NOTICES.md](./THIRD_PARTY_NOTICES.md) for the full license text.

## License

Copyright (C) 2026 Hengsheng Li. This project is free software under the [GNU General Public License v3.0 or later](./LICENSE) (`GPL-3.0-or-later`), with no warranty.

The GPL does not cover third-party material: SpireNet / spire-advisor code and weights stay under the MIT License ([THIRD_PARTY_NOTICES.md](./THIRD_PARTY_NOTICES.md)), and game data such as `schemas/spirenet/vocab.json` and `fair-localization-eng.json` belongs to the owners of Slay the Spire 2.

## Further Reading

- Player & developer guide: [docs/GUIDE.md](./docs/GUIDE.md)
- SpireNet 19M multiplayer co-op fine-tuning, autopilot & benchmarks: [docs/SPIRENET_COOP.md](./docs/SPIRENET_COOP.md)
- AI coding agent instructions: [AGENTS.md](./AGENTS.md)
