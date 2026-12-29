<!-- Auto-generated: edit root CHANGELOG.md and run python scripts/sync_docs_site.py -->

# Updates & Credits

Automatically synced from the player-facing notes of the latest 5 stable releases in [CHANGELOG.md](https://github.com/lithegreat/sts2-ai/blob/main/CHANGELOG.md).

## v0.4.0 (2026-12-29)

- **Updated co-op model (A10 blind eval, 400 games, 85.2% overall, mean floor 44.73)**: 2P 70.6% (113/160) | 3P 90.0% (90/100) | 4P 98.6% (138/140).
- **In-game Settings window & Card/Relic Blacklist**: Open the same Settings window either from the HUD header (`Set`) during a run or from the game's native Settings screen (`AI Helper Settings`, including on the main menu). Search and toggle any vanilla or third-party modded card/relic by localized name or ID (such as shop Circlets or double-edged mod relics), or right-click an offer row in Top Moves to quick-blacklist it.
- **Configurable blacklist scope**: Switch between "Permanent only" (shop, rewards, card rewards, treasure, Ancient relic offers, bundles, Dolly's Mirror duplication, and non-combat picks) and "Include combat picks" (also blocks temporary in-combat Choose-a-Card offers like Discovery). Starts empty by default, never blocks playing/removing/upgrading/discarding owned cards, and falls back safely when every option on a mandatory screen is blacklisted.
- Automatically synced with the `Sts2AiTeammate` companion add-on via shared core storage; added all 10 Steam Workshop language tags and updated demo video links.

## v0.3.6 (2026-12-29)

- Compact mode now lets you drag the top or bottom edge to change how many suggestions it shows (1–10, still 1 by default, remembered separately from the full panel).
- Performance improvements: eliminated per-frame floating badge layout resets and ancestor tree walks, skipped redundant HUD/What-If forecast rebuilds and repeated combat state scans while the screen is unchanged, removed per-frame idle work in Off mode, and batched core .NET inference projections (~10% faster 4P co-op forward passes).

## v0.3.5 (2026-12-29)

- Updated co-op model (A10 blind eval, 400 games, 84.5% overall, mean floor 44.78): 2P 65.6% (105/160) | 3P 95.0% (95/100) | 4P 98.6% (138/140).
- Faster startup and lower memory usage: no longer eagerly loads the Ironclad model at game launch when playing other characters, and shares the in-memory co-op model and per-run draw-pile tracking when co-installed with [STS2 AI Teammate (`Sts2AiTeammate`)](https://github.com/lithegreat/sts2-ai-teammate).
- Fixed an extra blank gap at the bottom of the HUD in Compact mode when no HUD extension is visible, isolated extension callbacks against exceptions, and canceled stale background What-If evaluation batches on screen transitions.
- Added a brief introduction to the `STS2 AI Teammate` companion add-on across all 10 Workshop languages.

## v0.3.4 (2026-12-28)

- Updated co-op model (A10 blind eval, 400 games, 84.5% overall): 2P 65.6% (105/160; without Fool 71.6%, with Fool 52.9%) | 3P 93.0% (93/100; without Fool 96.0%, with Fool 90.0%) | 4P 100.0% (140/140).
- Drag the top or bottom edge of the expanded panel to change how many suggestions it shows (1–10, 5 by default).
- Modes other than Standard (Daily, Dread, Blitz, Custom) are not supported yet: the panel shows a yellow banner saying suggestions and win rates may be unreliable, and keeps working.
- Added unified HUD extension support for the [STS2 AI Teammate (`Sts2AiTeammate`)](https://github.com/lithegreat/sts2-ai-teammate) add-on: when installed together, both mods share a single HUD panel with zero duplicate DLLs or models; zero visual change when used standalone.
- Fixed auto-play repeatedly clicking the disabled Proceed button (tripping the 5-failure auto-pause) while waiting for teammates to advance after an Act Boss in co-op, and cleared stale "Teammate is acting, hold on." banners during screen transitions.

## v0.3.3 (2026-12-27)

- The Workshop title now states Solo and Co-op support.
- Fixed several co-op hangs (especially with 4 players): getting stuck on "Teammate is acting, hold on."; no response for the rest of the run after a teammate ended combat right after your card selection; being unable to proceed while a teammate picked cards from a treasure relic.
- While a teammate chooses cards in combat (from cards, potions, relics or powers) or the AI suggests letting them go first, the panel shows a greyed preview and waits up to 10s, then continues; press ++f7++ or click a suggestion to skip.
- After voting on the map, a shared event or a treasure relic, auto-play now waits quietly instead of re-clicking, spamming map pings, switching its vote or overriding your manual pick.
- Auto-play no longer pauses itself by clicking disabled buttons during split-vote and treasure rock-paper-scissors animations.
- Faster and lighter AI: the bundled models use less than half the loading memory, and each in-combat prediction is about 40% faster.

## Credits

- Character weights come from [SpireNet](https://github.com/YuuLuo/spirenet); the observation and inference code is derived from SpireNet and [spire-advisor](https://github.com/YuuLuo/spire-advisor), by YuuLuo (MIT License).
- The co-op AI is this project's further fine-tune of [SpireNet-Universal](https://github.com/plebrother/spirenet-universal) by plebrother (MIT License).
- Open source under [GPL-3.0-or-later](https://github.com/lithegreat/sts2-ai/blob/main/LICENSE). Game assets belong to the owners of Slay the Spire 2.

If this helper made your runs more fun, consider giving it a thumbs up on the [Steam Workshop](https://steamcommunity.com/sharedfiles/filedetails/?id=3858623880)!
