# FAQ & Troubleshooting

Can't find your answer? Ask in the [Steam Workshop comments](https://steamcommunity.com/sharedfiles/filedetails/?id=3858623880) or open a [GitHub Issue](https://github.com/lithegreat/sts2-ai/issues).

## Peace of Mind

??? question "Is this cheating? Does the AI peek at my draw order?"
    No! The AI only sees what you can see on screen (hand, HP, enemy intents, unordered draw pile contents, map, and visible teammate info). It **never peeks at draw order, unrevealed events, or future drops**. Think of it as a very fast, observant co-pilot.

??? question "Will it mess up my save files?"
    No. Everything runs in memory and never touches your run saves; your panel position, theme, and speed preferences are stored cleanly through the game's official mod settings area.

??? question "Do I need Python, drivers, or extra apps?"
    Not at all. Just subscribe and launch the game. It also reuses its previous calculation when the screen hasn't changed, keeping CPU use and battery draw low.

??? question "In co-op, do my friends have to install it too?"
    No one is forced to use the same mode. It only controls **your own seat** using the game's normal multiplayer sync, so your teammates play however they like.

## Troubleshooting

??? question "The game says the version isn't supported or won't load the mod."
    Almost always because you're on the default branch. Right-click *Slay the Spire 2* in Steam → **Properties** → **Betas**, pick **`public-beta` (`v0.115.0+`)**, and update. See [Install & Setup](install.md).

??? question "The panel turned grey and stopped moving—what's wrong?"
    Usually one of these normal waits:

    - **Enemy turn / animation / another menu is open**: It wakes back up as soon as it's your turn.
    - **"Teammate is acting, hold on."**: A friend's action animation is playing.
    - **"Teammate is thinking hard" or "Waiting for ally"**: Waits up to 10s, or press ++f7++ / click a suggestion to skip right away.
    - **Co-op voting screen**: You've already voted, so it's quietly waiting for the rest of the team.

??? question "Auto mode (CMBT / FULL) suddenly switched itself back to ADV!"
    That's the **anti-stuck safeguard**: if auto-play fails to click a button 5 times in a row, it pauses back to `ADV` so it doesn't loop forever. Click the screen once or press ++f8++ to resume auto mode.

??? question "There's a yellow banner listing card names."
    That means a game update or another mod added cards the AI hasn't learned yet. It's just a heads-up—**auto-play continues normally**.

??? question "What should I include when reporting a bug?"
    Tell us **what screen you were on, solo vs. party size, and your character**—plus your `godot.log` if handy—on [GitHub Issues](https://github.com/lithegreat/sts2-ai/issues) or the Workshop comments!

## For Developers

If you want to build from source or explore how the co-op AI is trained, developer documentation lives in [docs/README.md](https://github.com/lithegreat/sts2-ai/blob/main/docs/README.md).
