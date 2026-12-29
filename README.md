**English** | [简体中文](./README.zh-CN.md)

# STS2 AI Assistant

[![Steam Workshop Subscribers](https://img.shields.io/steam/subscriptions/3858623880?style=flat-square&logo=steam&label=subscribers)](https://steamcommunity.com/sharedfiles/filedetails/?id=3858623880)
[![Steam Workshop Favorites](https://img.shields.io/steam/favorites/3858623880?style=flat-square&logo=steam&label=favorites)](https://steamcommunity.com/sharedfiles/filedetails/?id=3858623880)
[![Steam Workshop Views](https://img.shields.io/steam/views/3858623880?style=flat-square&logo=steam&label=views)](https://steamcommunity.com/sharedfiles/filedetails/?id=3858623880)

An in-game **AI advisor & auto-play mod (`Sts2AiAutoPlay`)** for **Slay the Spire 2**.

## Highlights

- **Ready for All 6 Solo Characters**: Ships built-in SpireNet `v2.2` models (~92% overall Ascension 10 win rate across Defect, Silent, Regent, Necrobinder, Ironclad, and Fool).
- **Multiplayer Co-op Support (2P / 3P / 4P)**: Automatically switches to co-op models in multiplayer, reads visible teammate hands, status, and votes, controls only your own seat, and briefly yields when a teammate has a better setup move.
- **Zero Setup for Players**: Runs locally inside the game—no Python, GPU, or external tools needed. Includes a draggable 10-language HUD with live-switchable Spire (game-art) and Classic UI themes, compact mode, floating card/button badges, and save/load safety guards.
- **Fair Play Only**: Uses only information visible on screen. Never reads RNG, draw-pile order, unrevealed events, or future drops.

## For Players

- **Game Requirement**: Steam *Slay the Spire 2* on the **`public-beta` branch (`v0.115.0` or later)**.
- **Game Modes**: Only Standard is supported for now. In Daily, Dread, Blitz and Custom runs the HUD warns that suggestions may be unreliable.
- **Install**: Subscribe on the [Steam Workshop](https://steamcommunity.com/sharedfiles/filedetails/?id=3858623880), or run `Install_Sts2AiAutoPlay.bat` from a packaged release.
- **In-Game Hotkeys**:
  - `F7`: Play the top recommended move once (or click any suggestion in the HUD)
  - `F8`: Switch mode (`Off` / `Advisor` / `Auto Combat` / `Auto Full Run`)
  - `F9`: Change auto-play speed (`0.10s` – `2.50s`)
  - `F10`: Collapse / expand the AI panel (drag header to move, double-click to reset)

Full player walkthrough & FAQ: **[GitHub Pages Player Guide](https://lithegreat.github.io/sts2-ai/)** (MkDocs source: [`site/docs/`](site/docs/)) · **[docs/GUIDE.md](./docs/GUIDE.md)**.

## For Developers

Requires Windows 11 or WSL2, `.NET 9 SDK` (`global.json`) and Python 3.12 (`.venv`). Multiplayer co-op models are trained in [lithegreat/sts2-ai-research](https://github.com/lithegreat/sts2-ai-research); see [docs/RELEASE.md](./docs/RELEASE.md) for how a release picks them up.

```bash
# Run tests
cd python && python -m pytest -q && cd ..
dotnet run --project tests/Sts2Rl.Tests/Sts2Rl.Tests.csproj --configuration Release

# Build & package the player mod
python scripts/package_player_mod.py
```

## Documentation

Browse the full categorized index in **[docs/README.md](./docs/README.md)**:

- **Player & Quickstart Guide**: [docs/GUIDE.md](./docs/GUIDE.md)
- **Architecture & Project Layout**: [docs/ARCHITECTURE.md](./docs/ARCHITECTURE.md)
- **Packaging & Release Guide**: [docs/RELEASE.md](./docs/RELEASE.md)
- **AI Agent Instructions**: [AGENTS.md](./AGENTS.md)

## Credits & License

- **SpireNet & spire-advisor (`YuuLuo`, MIT License)**: Solo model weights come from [YuuLuo/spirenet](https://github.com/YuuLuo/spirenet); the fair observation encoder and .NET inference engine are derived from it and [YuuLuo/spire-advisor](https://github.com/YuuLuo/spire-advisor). See [THIRD_PARTY_NOTICES.md](./THIRD_PARTY_NOTICES.md).
- **SpireNet-Universal (`plebrother`, MIT License)**: The built-in co-op model is this project's further fine-tune of [plebrother/spirenet-universal](https://github.com/plebrother/spirenet-universal).
- **License**: Copyright (C) 2026 Hengsheng Li, licensed under [GPL-3.0-or-later](./LICENSE) (third-party SpireNet components remain MIT; game data belongs to the owners of Slay the Spire 2).
