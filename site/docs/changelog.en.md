<!-- Auto-generated: edit root CHANGELOG.md and run python scripts/sync_docs_site.py -->

# Updates & Credits

Automatically synced from the player-facing notes of the latest 5 stable releases in [CHANGELOG.md](https://github.com/lithegreat/sts2-ai/blob/main/CHANGELOG.md).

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

## v0.3.2 (2026-12-27)

- Added a native *Slay the Spire 2* Card Reward / Rewards-styled **Spire** HUD theme (using the game's curved parchment ribbon banner with right-ear collapse clasp, two-layer torn-edge reward frame & darkened backing, teal/gold reward rows, pointed hexagonal buttons, and localized game fonts) while preserving the original **Classic** theme; fresh installs default to Spire while existing users with saved settings stay on Classic after updating, and you can switch live anytime from the HUD header (`Spire` / `Classic`, saved automatically).
- Improved hand-drawn highlight frame antialiasing and curve sampling density to eliminate jagged edges on rotated cards and rounded corners, and fixed the highlight frame and badge disappearing while dragging a hand card.

## v0.3.1 (2026-12-27)

- The top recommended action (card, button, map node, shop item, potion, etc.) is now circled in a hand-drawn gold ink stroke; hand card frames are occluded naturally by overlapping cards on top, and recommended potion discards mark the potion bar icon in red.
- Picking up a targeted card or aiming a potion now shows AI probabilities on each enemy or co-op teammate with the best target highlighted; co-op rest sites support recommending and executing Mend on teammates (teammates are tagged only while choosing whom to Mend).
- Updated co-op model (A10 blind eval, 400 games, 82.0% overall): 2P 60.6% (97/160; without Fool 67.9%, with Fool 45.1%) | 3P 91.0% (91/100; without Fool 96.0%, with Fool 86.0%) | 4P 100.0% (140/140; without Fool 100.0%, with Fool 100.0%).
- Fixed the panel and tags disappearing while a co-op teammate is acting: they now keep updating in greyed preview mode with a "teammate is acting" note while auto-play waits, and concurrent co-op card selection prompts no longer shadow each other.
- Teammate notes and alerts now show below the recommendations so click targets stay put; fixed the panel sometimes not shrinking back after a note disappears.
- Fixed full-belt potion swapping on reward screens with full swap (discard + acquire) win rate change forecasts, and tightened pointless potion-discard filtering across reward, shop, and event screens (preserving Belt Buckle, Delicate Frond, Petrified Toad, and Entropic Brew exemptions and preventing immediate discard of potions bought on the same shop visit).
- Fixed highlight frame and tag offsets on treasure chest relics and fixed the potion popup's drink tag covering the discard button.
- Added safe guaranteed poison-lethal instant EndTurn, Fiddle × Gambling Chip 0-discard safeguard, Dolly's Mirror anti-Curse copy ban, and post-relic 1-step pre-inference for skipped card rewards.

## v0.3.0 (2026-12-26)

- Options on card rewards, shop, treasure, ancient events and rest sites show the estimated win rate change as a signed percentage: cards, relics, potions, removal, upgrades, enchantments, transforms (expected value), discarding a potion (also in combat), healing, reroll (expected value), and the other rest site actions such as lifting, kindling, cooking ("best") and cloning. Skip/leave is tagged "base", the point the other changes are measured from. "best" marks removal, smithing and cooking values that assume the best cards; "avg" marks the reroll and transform averages. Relics with a pickup effect show none.
- Outside combat the win rate no longer counts choices not yet made, so current win rate plus an option's change is usually what you see afterwards.
- Win rate tags and probability tags have separate switches; clickable buttons have their own color, unlike read-only figures.
- How likely the AI is to use a potion shows under its icon and next to the popup's use/throw button.
- Fixed upgrade and removal screens tagging only one Strike or Defend, tags jumping to another card on hover, and tags piling up at the top after scrolling.
- The win rate now shows how much the latest step changed it (win rate, value and HP colors follow the local stock market convention; green up, red down in English).
- The smallest win rate change to show is adjustable on the panel (default 0.3 points).
- The panel now warns you and lists the names when it sees cards the model does not know (new game cards or cards from other mods).
- Playing an unsupported custom character (solo or co-op) now shows "Current character is not supported" instead of waiting forever.
- Fixed errors logged while loading a saved run ("Continue").
- The panel no longer empties while waiting for the next step; win rate and other figures stay visible.
- Less stutter: the panel and badges only restyle when something changes, and models load in the background when you switch characters.
- Much stronger co-op model (SpireNet-Universal) for 2–4 players. The co-op win rate and remaining floors are retrained for it, and co-op now shows per-option win rate changes too.

## Credits

- Character weights come from [SpireNet](https://github.com/YuuLuo/spirenet); the observation and inference code is derived from SpireNet and [spire-advisor](https://github.com/YuuLuo/spire-advisor), by YuuLuo (MIT License).
- The co-op AI is this project's further fine-tune of [SpireNet-Universal](https://github.com/plebrother/spirenet-universal) by plebrother (MIT License).
- Open source under [GPL-3.0-or-later](https://github.com/lithegreat/sts2-ai/blob/main/LICENSE). Game assets belong to the owners of Slay the Spire 2.

If this helper made your runs more fun, consider giving it a thumbs up on the [Steam Workshop](https://steamcommunity.com/sharedfiles/filedetails/?id=3858623880)!
