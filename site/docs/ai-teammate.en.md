# AI Teammate Add-on Guide

Want to play 2–4 player co-op solo in one window, or fill 1–2 empty seats when queuing with a friend? Add the companion mod **AI Teammate (`Sts2AiTeammate`)** to recruit **1–3 SpireNet co-op AI teammates** straight from your host lobby!

- **Ultra-lightweight (~85 KB)**: Directly reuses `Sts2AiAutoPlay`'s pure-.NET 9 engine and `COOP.snm` co-op model with zero duplicate DLLs or weights—whenever the main mod updates its model, your AI teammates upgrade automatically.
- **Solo + AI or Hybrid Friend Lobbies**: Play **1 Human + 1–3 AI** offline in a single window, or mix AI bots with real friends (**2 Humans + 1–2 AI**).
- **Host-only install**: When playing with friends, **only the host needs `Sts2AiTeammate`**—joining friends don't have to install it.

[Subscribe on Steam Workshop](https://steamcommunity.com/sharedfiles/filedetails/?id=3865124550){ .md-button .md-button--primary }
[Main Mod on Workshop](https://steamcommunity.com/sharedfiles/filedetails/?id=3858623880){ .md-button }
[GitHub Repository](https://github.com/lithegreat/sts2-ai-teammate){ .md-button }

!!! warning "Before You Start"
    1. Make sure *Slay the Spire 2* is on the **`public-beta` branch (`v0.115.0` or later)** (see [Install & Setup](install.md)).
    2. Enable **both** **AI Helper & Auto-Play (`Sts2AiAutoPlay >= 0.3.4`)** and **AI Teammate (`Sts2AiTeammate`)** in your mod settings.

---

## 3-Step Quick Start

<div class="grid cards" markdown>

-   **① Subscribe & Enable Both Mods**

    ---

    Subscribe to **AI Teammate** on Steam Workshop (Steam will prompt you to subscribe to the main mod too), then confirm both are enabled in game settings.

-   **② Multiplayer → Host**

    ---

    Open **Multiplayer → Host** from the main menu. A Spire-styled **AI Teammates** panel appears in the top-right corner of the lobby.

-   **③ Click `+ Add AI Teammate` & Play**

    ---

    Add up to 3 AI teammates, pick any of the 6 characters from the dropdown, customize their names (saved automatically), and hit Start!

</div>

!!! tip "Save & Load + QuickSL"
    - **Automatic Rejoin (`LoadRunLobby`)**: Loading a multiplayer save with AI teammates automatically reconnects and readies all saved bots.
    - **`QuickSL` & `RitsuLib` Compatible**: Includes built-in compatibility for **QuickSL** multiplayer fast save/load (bots auto-approve and clear reload barriers instantly) and **RitsuLib** lobby checksums.

---

## Unified HUD & Toolbar

Once in a run, **AI Teammate** embeds cleanly at the bottom of `Sts2AiAutoPlay`'s own HUD panel—no second floating window—and automatically matches your language (all 10 game languages), theme, and Compact mode.

### Toolbar Controls

| Control | What It Does |
| --- | --- |
| **Pause / Resume (++f6++)** | Pause or resume all AI teammates anytime; ++f6++ toggles it without overlapping ++f7++–++f10++. |
| **Voting Mode** | Defaults to **Follow Human** (bots mirror your map & shared event votes; switching back from Auto withdraws stale independent votes). Click to toggle **AI Auto**. |
| **Action Speed** | Same 6 pacing presets (`0.10s`–`2.50s`) as the main mod; **left-click / right-click** cycles forward or backward. |
| **Combat Cooperation** | Two modes:<br>— **Play Together**: Bots play alongside you with `CoopYieldGuard` yielding when the model wants you to act first;<br>— **Player First**: Bots wait until you finish your turn and click End Turn before playing out their hands. |

---

## Live AI Hand Inspection & Manual Commanding

You can inspect every AI teammate's hand and potions live—and **manually order their exact play** whenever you want!

1. Click **`▸` / `▾`** beside any AI teammate's name to expand their drawer (works in **both Expanded and Compact mode**).
2. Inside you'll see their live **Potions**, **Hand Cards**, and **End Turn** button:
   - Buttons marked with a gold **`★`** and percentage show the AI model's top recommendation.
   - Click any card or potion to order that bot to play it immediately; if it needs a target, an **inline target picker** (enemies or allies) pops up right inside the drawer.

---

## Player-First Co-op Details

- **Non-stealing treasure relic voting**: At shared treasure chests, AI teammates wait for you to pick your relic first and never compete for the relic you chose.
- **Campfire healing (Mend)**: At rest sites, AI bots evaluate party HP and use **Mend** to heal wounded teammates.
- **Act Boss progression**: After defeating an Act Boss and claiming rewards, AI bots automatically vote to move to the next act.

---

## Quick FAQ

??? question "Can I combine `FULL` auto-play with AI Teammate to watch 4 AI bots play?"
    Yes! Press ++f8++ to set the main mod to `FULL` and watch a full 4-bot SpireNet squad climb the Spire together (100% A10 blind-eval win rate in 4P!).

??? question "Do my real friends need to install AI Teammate in a hybrid lobby?"
    **No.** AI bots are driven completely on the host through vanilla multiplayer messages—your friends can join normally without installing `Sts2AiTeammate`.

??? question "Why don't I see the AI Teammates panel in the lobby?"
    Double-check that: (1) both `Sts2AiAutoPlay >= 0.3.4` and `Sts2AiTeammate` are enabled in game settings, and (2) you opened **Multiplayer → Host** (only the host can add AI teammates).
