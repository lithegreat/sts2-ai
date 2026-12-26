using Godot;
using Sts2Rl.Inference;

namespace Sts2AiAutoPlay;

/// <summary>
/// Centralized dark glassmorphic visual system for the in-game AI HUD overlay.
/// </summary>
internal static class HudTheme
{
    // Core dark slate / obsidian palette tailored to Slay the Spire 2.
    public static readonly Color PanelBg = new(0.055f, 0.071f, 0.110f, 0.92f);
    public static readonly Color PanelBorder = new(0.24f, 0.30f, 0.42f, 0.72f);
    public static readonly Color PanelBorderDrag = new(0.95f, 0.76f, 0.32f, 0.95f);
    public static readonly Color HeaderBg = new(0.090f, 0.114f, 0.172f, 0.96f);
    public static readonly Color SurfaceBg = new(0.098f, 0.125f, 0.188f, 0.86f);
    public static readonly Color SurfaceBorder = new(0.22f, 0.28f, 0.40f, 0.52f);
    public static readonly Color DividerColor = new(0.25f, 0.32f, 0.45f, 0.35f);

    // Clickable things are blue with a bright border, read-only information is flat grey without one, and
    // unavailable buttons are plain grey.
    public static readonly Color ClickableBg = new(0.12f, 0.25f, 0.44f, 0.95f);
    public static readonly Color ClickableBorder = new(0.40f, 0.70f, 0.98f, 0.95f);
    // Switches that are off and modes not selected.
    public static readonly Color ClickableOffBg = new(0.07f, 0.11f, 0.19f, 0.88f);
    public static readonly Color ClickableOffBorder = new(0.40f, 0.70f, 0.98f, 0.48f);
    public static readonly Color InfoBg = new(0.13f, 0.14f, 0.16f, 0.62f);
    private static readonly Color DisabledBg = new(0.19f, 0.20f, 0.22f, 0.75f);
    private static readonly Color DisabledBorder = new(0.36f, 0.38f, 0.42f, 0.55f);

    // Typography hierarchy.
    public static readonly Color TextPrimary = new(0.95f, 0.97f, 1.00f, 1.0f);
    public static readonly Color TextSecondary = new(0.71f, 0.78f, 0.88f, 1.0f);
    public static readonly Color TextMuted = new(0.50f, 0.57f, 0.68f, 1.0f);
    public static readonly Color GoldAccent = new(0.98f, 0.82f, 0.36f, 1.0f);

    // Semantic accents.
    public static readonly Color AccentOff = new(0.52f, 0.58f, 0.67f, 1.0f);
    public static readonly Color AccentAdvisor = new(0.22f, 0.74f, 0.97f, 1.0f);
    public static readonly Color AccentCombat = new(0.96f, 0.62f, 0.09f, 1.0f);
    public static readonly Color AccentFull = new(0.09f, 0.76f, 0.52f, 1.0f);
    public static readonly Color AccentDanger = new(0.96f, 0.36f, 0.42f, 1.0f);

    public static Color GetModeAccent(AiModMode mode) => mode switch
    {
        AiModMode.Advisor => AccentAdvisor,
        AiModMode.AutoCombat => AccentCombat,
        AiModMode.AutoFullRun => AccentFull,
        _ => AccentOff
    };

    private static bool RedRises(string language) => language is "zhs" or "zht" or "jpn" or "kor";

    /// <summary>Color of a rise or fall, following the stock market convention of the HUD language.</summary>
    public static Color GetChangeColor(float change, string language)
    {
        bool redRises = RedRises(language);
        if (change > 0f)
        {
            return redRises ? AccentDanger : AccentFull;
        }
        if (!redRises)
        {
            return AccentDanger;
        }
        return language == "kor" ? AccentAdvisor : AccentFull;
    }

    /// <summary>Good/bad color of a 0..1 ratio (win rate, remaining HP), in the language's rise/fall colors.</summary>
    public static Color GetWinRateColor(float winProb, string language)
    {
        if (winProb >= 0.62f) return GetChangeColor(1f, language);
        if (winProb >= 0.38f) return GoldAccent;
        return GetChangeColor(-1f, language);
    }

    public static Color GetValueColor(float value, string language)
    {
        if (value >= 0.25f) return GetChangeColor(1f, language);
        if (value <= -0.25f) return GetChangeColor(-1f, language);
        // Korea's falling color is the usual neutral blue, so its middle band needs another one.
        return language == "kor" ? GoldAccent : AccentAdvisor;
    }

    public static StyleBoxFlat CreateMainPanelStyle(Color modeAccent, bool isDragging)
    {
        Color border = isDragging
            ? PanelBorderDrag
            : new Color(
                Mathf.Lerp(PanelBorder.R, modeAccent.R, 0.38f),
                Mathf.Lerp(PanelBorder.G, modeAccent.G, 0.38f),
                Mathf.Lerp(PanelBorder.B, modeAccent.B, 0.38f),
                0.86f);

        var style = new StyleBoxFlat
        {
            BgColor = PanelBg,
            BorderColor = border,
            AntiAliasing = true,
            ShadowColor = new Color(0f, 0f, 0f, isDragging ? 0.62f : 0.46f),
            ShadowSize = isDragging ? 20 : 14,
            ShadowOffset = isDragging ? new Vector2(0, 8) : new Vector2(0, 5),
            ContentMarginLeft = 0,
            ContentMarginRight = 0,
            ContentMarginTop = 0,
            ContentMarginBottom = 0
        };
        style.SetBorderWidthAll(isDragging ? 2 : 1);
        style.SetCornerRadiusAll(12);
        return style;
    }

    public static StyleBoxFlat CreateHeaderStyle(bool isDragging, bool isCollapsed)
    {
        var style = new StyleBoxFlat
        {
            BgColor = isDragging ? new Color(0.13f, 0.16f, 0.24f, 0.98f) : HeaderBg,
            BorderColor = DividerColor,
            BorderWidthBottom = isCollapsed ? 0 : 1,
            CornerRadiusTopLeft = 11,
            CornerRadiusTopRight = 11,
            CornerRadiusBottomLeft = isCollapsed ? 11 : 0,
            CornerRadiusBottomRight = isCollapsed ? 11 : 0,
            AntiAliasing = true,
            ContentMarginLeft = 10,
            ContentMarginRight = 8,
            ContentMarginTop = 7,
            ContentMarginBottom = 7
        };
        return style;
    }

    public static StyleBoxFlat CreateStatusDotStyle(Color color)
    {
        var style = new StyleBoxFlat
        {
            BgColor = color,
            AntiAliasing = true,
            ShadowColor = new Color(color.R, color.G, color.B, 0.55f),
            ShadowSize = 4
        };
        style.SetCornerRadiusAll(5);
        return style;
    }

    public static StyleBoxFlat CreatePillStyle(Color accent, float bgAlpha = 0.20f, float borderAlpha = 0.65f, int radius = 6)
    {
        var style = new StyleBoxFlat
        {
            BgColor = new Color(accent.R, accent.G, accent.B, bgAlpha),
            BorderColor = new Color(accent.R, accent.G, accent.B, borderAlpha),
            AntiAliasing = true,
            ContentMarginLeft = 7,
            ContentMarginRight = 7,
            ContentMarginTop = 2,
            ContentMarginBottom = 2
        };
        style.SetBorderWidthAll(1);
        style.SetCornerRadiusAll(radius);
        return style;
    }

    public static StyleBoxFlat CreateCardStyle(Color? bg = null, Color? border = null, int radius = 8, int padX = 8, int padY = 6)
    {
        var style = new StyleBoxFlat
        {
            BgColor = bg ?? SurfaceBg,
            BorderColor = border ?? SurfaceBorder,
            AntiAliasing = true,
            ContentMarginLeft = padX,
            ContentMarginRight = padX,
            ContentMarginTop = padY,
            ContentMarginBottom = padY
        };
        style.SetBorderWidthAll(1);
        style.SetCornerRadiusAll(radius);
        return style;
    }

    public static StyleBoxFlat CreateInfoStyle(int radius, int padX, int padY) =>
        CreateCardStyle(InfoBg, Colors.Transparent, radius, padX, padY);

    public static void ApplyToggleStyle(Button button, bool on) => ApplyButtonTheme(
        button,
        bg: on ? ClickableBg : ClickableOffBg,
        border: on ? ClickableBorder : ClickableOffBorder,
        fontColor: on ? TextPrimary : TextSecondary,
        fontSize: 11,
        radius: 7,
        padX: 6,
        padY: 5);

    public static StyleBoxFlat CreateButtonBox(
        Color bg,
        Color border,
        int radius = 7,
        int padX = 8,
        int padY = 5,
        int borderWidth = 1)
    {
        var style = new StyleBoxFlat
        {
            BgColor = bg,
            BorderColor = border,
            AntiAliasing = true,
            ContentMarginLeft = padX,
            ContentMarginRight = padX,
            ContentMarginTop = padY,
            ContentMarginBottom = padY
        };
        style.SetBorderWidthAll(borderWidth);
        style.SetCornerRadiusAll(radius);
        return style;
    }

    public static void ApplyButtonTheme(
        Button button,
        Color bg,
        Color border,
        Color fontColor,
        int fontSize = 12,
        int radius = 7,
        int padX = 8,
        int padY = 5)
    {
        Color hoverBg = bg.Lightened(0.14f);
        hoverBg.A = Mathf.Min(1f, bg.A + 0.10f);
        Color hoverBorder = border.Lightened(0.18f);
        hoverBorder.A = Mathf.Min(1f, border.A + 0.15f);

        Color pressedBg = bg.Darkened(0.12f);
        pressedBg.A = Mathf.Min(1f, bg.A + 0.12f);

        button.FocusMode = Control.FocusModeEnum.None;
        button.MouseDefaultCursorShape = Control.CursorShape.PointingHand;

        button.AddThemeStyleboxOverride("normal", CreateButtonBox(bg, border, radius, padX, padY));
        button.AddThemeStyleboxOverride("hover", CreateButtonBox(hoverBg, hoverBorder, radius, padX, padY));
        button.AddThemeStyleboxOverride("pressed", CreateButtonBox(pressedBg, border, radius, padX, padY));
        button.AddThemeStyleboxOverride("disabled", CreateButtonBox(DisabledBg, DisabledBorder, radius, padX, padY));
        button.AddThemeStyleboxOverride("focus", new StyleBoxEmpty());

        button.AddThemeFontSizeOverride("font_size", fontSize);
        button.AddThemeColorOverride("font_color", fontColor);
        button.AddThemeColorOverride("font_hover_color", TextPrimary);
        button.AddThemeColorOverride("font_pressed_color", TextPrimary);
        button.AddThemeColorOverride("font_disabled_color", TextMuted);
    }

    public static void ApplySegmentedModeStyle(Button button, AiModMode mode, bool active)
    {
        Color accent = GetModeAccent(mode);
        if (active)
        {
            ApplyButtonTheme(
                button,
                bg: new Color(accent.R, accent.G, accent.B, 0.28f),
                border: new Color(accent.R, accent.G, accent.B, 0.90f),
                fontColor: TextPrimary,
                fontSize: 11,
                radius: 6,
                padX: 4,
                padY: 5);
        }
        else
        {
            ApplyButtonTheme(
                button,
                bg: ClickableOffBg,
                border: ClickableOffBorder,
                fontColor: TextSecondary,
                fontSize: 11,
                radius: 6,
                padX: 4,
                padY: 5);
        }
    }

    public static void ApplyActionRowStyle(PanelContainer row, bool isTop, bool isHovered)
    {
        Color bg;
        Color border;
        if (isTop)
        {
            bg = isHovered
                ? new Color(0.24f, 0.20f, 0.10f, 0.92f)
                : new Color(0.16f, 0.14f, 0.08f, 0.86f);
            border = isHovered
                ? new Color(1.00f, 0.86f, 0.42f, 0.95f)
                : new Color(0.95f, 0.76f, 0.28f, 0.68f);
        }
        else
        {
            bg = isHovered ? ClickableBg : ClickableOffBg;
            border = isHovered ? ClickableBorder : ClickableOffBorder;
        }

        row.AddThemeStyleboxOverride("panel", CreateCardStyle(bg, border, radius: 7, padX: 8, padY: 5));
    }

    public static void ApplyProgressBarStyle(ProgressBar bar, bool isTop)
    {
        var bg = new StyleBoxFlat
        {
            BgColor = new Color(0.04f, 0.06f, 0.10f, 0.85f),
            AntiAliasing = true
        };
        bg.SetCornerRadiusAll(3);

        var fill = new StyleBoxFlat
        {
            BgColor = isTop
                ? new Color(0.96f, 0.76f, 0.24f, 0.95f)
                : new Color(0.25f, 0.68f, 0.96f, 0.85f),
            AntiAliasing = true
        };
        fill.SetCornerRadiusAll(3);

        bar.AddThemeStyleboxOverride("background", bg);
        bar.AddThemeStyleboxOverride("fill", fill);
    }

    public static StyleBoxFlat CreateHighlightFrameStyle(Color color)
    {
        var frame = new StyleBoxFlat
        {
            DrawCenter = false,
            BorderColor = color,
            AntiAliasing = true,
            ShadowColor = new Color(color, 0.35f),
            ShadowSize = 10
        };
        frame.SetBorderWidthAll(3);
        frame.SetCornerRadiusAll(10);
        return frame;
    }

    public static StyleBoxFlat CreatePreviewBadgeStyle()
    {
        var style = CreateFloatingBadgeStyle(isTop: false, probability: 0.25f);
        style.BgColor = new Color(0.11f, 0.12f, 0.13f, 0.90f);
        style.BorderColor = TextMuted;
        return style;
    }

    public static StyleBoxFlat CreateFloatingBadgeStyle(bool isTop, float probability)
    {
        if (isTop)
        {
            var top = new StyleBoxFlat
            {
                BgColor = new Color(0.13f, 0.10f, 0.04f, 0.94f),
                BorderColor = new Color(1.00f, 0.84f, 0.32f, 0.98f),
                AntiAliasing = true,
                ShadowColor = new Color(0f, 0f, 0f, 0.55f),
                ShadowSize = 6,
                ShadowOffset = new Vector2(0, 2),
                ContentMarginLeft = 8,
                ContentMarginRight = 8,
                ContentMarginTop = 3,
                ContentMarginBottom = 3
            };
            top.SetBorderWidthAll(2);
            top.SetCornerRadiusAll(10);
            return top;
        }

        bool isSecondary = probability >= 0.10f;
        var style = new StyleBoxFlat
        {
            BgColor = isSecondary
                ? new Color(0.06f, 0.10f, 0.17f, 0.88f)
                : new Color(0.06f, 0.08f, 0.12f, 0.74f),
            BorderColor = isSecondary
                ? new Color(0.32f, 0.76f, 0.98f, 0.82f)
                : new Color(0.45f, 0.53f, 0.66f, 0.48f),
            AntiAliasing = true,
            ShadowColor = new Color(0f, 0f, 0f, 0.38f),
            ShadowSize = 4,
            ShadowOffset = new Vector2(0, 1),
            ContentMarginLeft = 7,
            ContentMarginRight = 7,
            ContentMarginTop = 2,
            ContentMarginBottom = 2
        };
        style.SetBorderWidthAll(1);
        style.SetCornerRadiusAll(9);
        return style;
    }
}
