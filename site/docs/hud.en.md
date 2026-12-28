# Reading the Panel & Highlights

This page walks through every visual piece on screen so nothing feels mysterious.

## Moving & Resizing the Panel

- **Drag it anywhere**: Hold the **title bar** and move the panel wherever you like—it remembers the spot.
- **Snap back to default**: **Double-click the title bar** to return to the top-right corner.
- **Collapse / Expand**: Press ++f10++ or click the clasp on the right side of the header.
- **Compact Mode**: Click **Compact** in the header to keep only the #1 suggestion visible; click **Full** to bring back the list.
- **Number of Suggestions**: In the expanded panel, drag its **top or bottom edge** to show more or fewer suggestions (1–10, 5 by default, remembered). With fewer legal moves than that, only those are listed.
- **Opacity**: Use the opacity button to fade the panel if you want less screen clutter.

## Two Visual Themes (Switch Live)

- **Spire Theme (default for new players)**: Styled after the game's native Card Reward screen—parchment ribbon header, torn-edge frame, and hexagonal buttons.
- **Classic Theme**: A sleek dark frosted-glass panel (kept automatically if you already had saved settings from an older version).
- Click the **Spire / Classic** button in the header to switch instantly.

## Toolbar Buttons (Left to Right)

1. **Step (`F7`)**: Play the #1 suggestion right now.
2. **Speed (`F9`)**: Cycle auto-play delay (left/right-click).
3. **`Δ` Threshold**: Filters out tiny win-rate swings in the header (default `0.3` pp; left/right-click for `0.1`–`5.0`).
4. **Win Rate**: Toggles the `+X%` / `-X%` choice estimate badges outside combat.
5. **Prob**: Toggles card probability badges, the gold highlight frame, and targeting tags.

!!! info "Spotting Clickable Buttons"
    Controls with a **bright border** can be clicked; **recessed dark boxes** are read-only info; **solid grey** buttons are temporarily unavailable.

## On-Screen Highlights

### 1. The Gold Ink Circle (Top Pick)

The AI's favorite move—whether a card, button, map node, or shop item—gets circled in a **shimmering hand-drawn gold frame**.

- If the top move is **discarding a potion**, the circle turns **red** and reads `★ Discard X%`.
- While dragging a hand card, the frame and badge smoothly follow it.
- Toggle **Prob** in the toolbar to hide the circle anytime.

### 2. Target Tags (Who to Hit?)

When you pick up a targeted card or aim a potion, **every valid enemy or co-op teammate shows its recommendation percentage**:

- The best target gets a **`★`** and a gold circle.
- In co-op campfires, heal probabilities appear on the Heal button first, then move onto each teammate once you enter targeting.

### 3. Potions (Top Bar & Popup)

- **Top bar**: Shows the probability to **use** each potion underneath its icon. Hovering the potion bar hides the tags so tooltips stay readable.
- **Inside the popup**: Drink/Throw and Discard each show their own badge to the left of the button.

### 4. Why Did the Panel Turn Grey?

- **Enemy turn / animations / another menu is open**: The panel keeps your last win rate visible and greys out suggestions until it's your turn again.
- **Co-op teammate acting or choosing cards**: It greys out with a friendly message (see [Playing Co-op with Friends](coop.md)).

## Languages & Notice Banners

- **10 Languages**: Follows your game language automatically (English, Simplified/Traditional Chinese, German, French, Japanese, Korean, Brazilian Portuguese, Russian, and Spanish).
- **Yellow Unknown-Card Banner**: If a game update or another mod adds cards the AI hasn't seen before, a yellow banner lists them by name. It's just an FYI—**auto-play keeps going**.
- **Unsupported Characters**: Custom characters from other mods don't have a bundled model, so the HUD notes this and stays idle.
- **Yellow Non-Standard-Mode Banner**: Modes other than Standard (Daily, Dread, Blitz, Custom) are not supported yet. The banner stays up in those modes; suggestions and auto-play still work, but may be unreliable, and so may the win rates.

## Next Step

👉 Curious what `+2.5%` or **Expected** means next to a card reward? Check out [**Reading Win-Rate Numbers**](win-rate-estimates.md).
