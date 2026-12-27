# Reading Win-Rate Numbers

On rewards, shops, treasure rooms, and campfires, you'll see signed percentages like `+2.5%` or `-0.8%` next to each choice. Here's how to read them in two seconds.

## The Simple Rule

**`Current win rate` + `number next to option` ≈ `your new win rate after picking it`.**

For example:

> You just won an elite fight and the panel shows **`78.0%`** win rate.
> Your three card rewards show:
>
> - Card A: **`+2.5%`** → Taking it lifts your odds to roughly **80.5%** (best pick!)
> - Card B: **`-0.6%`** → Taking it may clog your deck, dropping you to **77.4%**
> - Skip: **`Baseline`** → Skipping leaves you at **78.0%**

!!! tip "Why can the actual number be slightly different afterwards?"
    If picking a card or item triggers **something else at the same time** (like a relic passive, healing, or another reward), the real win rate afterwards can shift a little. That's completely normal.

## Understanding Colors

Colors match local stock-market conventions for your game language:

- **English & most languages**: **Green = up (better)**, **Red = down (worse)**
- **Chinese & Japanese**: Red = up, Green = down
- **Korean**: Red = up, Blue = down

The "last move change" next to the header win rate hides tiny noise smaller than your **`Δ`** threshold (default `0.3` pp; adjust anytime in the toolbar). Option estimates themselves are never filtered by `Δ`.

## What Do the Labels Mean?

| Label | What It Means | Where You'll See It |
| --- | --- | --- |
| Direct `+1.8%` / `-0.5%` | **Exact estimated change** from taking it | Card rewards, shop cards/relics/potions (gold subtracted), campfire heal, single upgrades/removals, treasure & ancient relics |
| <span class="manual-badge">Max</span> | **Best-case gain** if you pick the ideal card | Shop removal (cost subtracted), remove/upgrade rewards, Smith & Cook—matches the new win rate when you pick that best card (or pair) |
| <span class="manual-badge manual-badge--teal">Expected</span> | **Average outcome** (actual roll may be higher or lower) | **Rerolls** and random **transforms**. Averages the public card pool and usually takes 1–2 seconds to appear |
| <span class="manual-badge manual-badge--red">Discard</span> | Effect of **throwing this potion away** (not drinking it!) | Inside the potion popup beside Discard (including during combat) |
| `Baseline` | **Do nothing / leave** | Skip card reward, skip treasure, leave shop—serves as the reference point |

## What Isn't Estimated?

- **Normal combat moves** (except discarding a potion via its popup)
- **Dig** (random relic) and most standard **event choices**
- **Relics with immediate complex on-obtain effects** (around a quarter of relics and most Neow relics), such as relics that instantly add cards, upgrade cards, or alter gold/max HP

!!! note "In Multiplayer Co-op"
    You only see numbers on **your own choices**, and they reflect the change to your **team's** win rate. In 3- and 4-player runs, win rate is often so high that many options show `0.0%`—lean on the recommendation percentages in those cases.

## Next Step

👉 Heading into a lobby with friends? Read [**Playing Co-op with Friends**](coop.md).
