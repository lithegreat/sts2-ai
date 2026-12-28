using System;
using System.Collections.Generic;
using Godot;
using Sts2Rl.Inference;

namespace Sts2AiAutoPlay;

/// <summary>
/// Dual visual system for the in-game AI HUD overlay:
/// - <see cref="HudStyle.Spire"/>: matches Slay the Spire 2's Card Reward / Rewards screen art style
///   (parchment ribbon banner <c>reward_banner.png</c>, torn-edge panel <c>reward_panel.png</c>,
///   teal gloss reward rows <c>reward_item_button.png</c>, pointed hexagonal buttons
///   <c>reward_skip_button.png</c>, warm cream typography, and localized game fonts).
/// - <see cref="HudStyle.Classic"/>: preserves the original dark glassmorphic slate-blue HUD.
/// </summary>
internal static class HudTheme
{
    // --- Classic (original dark glassmorphic) palette ---
    private static readonly Color ClassicPanelBg = new(0.055f, 0.071f, 0.110f, 0.92f);
    private static readonly Color ClassicPanelBorder = new(0.24f, 0.30f, 0.42f, 0.72f);
    private static readonly Color ClassicPanelBorderDrag = new(0.95f, 0.76f, 0.32f, 0.95f);
    private static readonly Color ClassicHeaderBg = new(0.090f, 0.114f, 0.172f, 0.96f);
    private static readonly Color ClassicHeaderDragBg = new(0.13f, 0.16f, 0.24f, 0.98f);
    private static readonly Color ClassicSurfaceBg = new(0.098f, 0.125f, 0.188f, 0.86f);
    private static readonly Color ClassicSurfaceBorder = new(0.22f, 0.28f, 0.40f, 0.52f);
    private static readonly Color ClassicDividerColor = new(0.25f, 0.32f, 0.45f, 0.35f);

    private static readonly Color ClassicClickableBg = new(0.12f, 0.25f, 0.44f, 0.95f);
    private static readonly Color ClassicClickableBorder = new(0.40f, 0.70f, 0.98f, 0.95f);
    private static readonly Color ClassicClickableOffBg = new(0.07f, 0.11f, 0.19f, 0.88f);
    private static readonly Color ClassicClickableOffBorder = new(0.40f, 0.70f, 0.98f, 0.48f);
    private static readonly Color ClassicStepBg = new(0.14f, 0.36f, 0.58f, 0.92f);
    private static readonly Color ClassicStepBorder = new(0.32f, 0.76f, 0.98f, 0.85f);
    private static readonly Color ClassicInfoBg = new(0.13f, 0.14f, 0.16f, 0.62f);
    private static readonly Color ClassicDisabledBg = new(0.19f, 0.20f, 0.22f, 0.75f);
    private static readonly Color ClassicDisabledBorder = new(0.36f, 0.38f, 0.42f, 0.55f);

    private static readonly Color ClassicTextPrimary = new(0.95f, 0.97f, 1.00f, 1.0f);
    private static readonly Color ClassicTextSecondary = new(0.71f, 0.78f, 0.88f, 1.0f);
    private static readonly Color ClassicTextMuted = new(0.50f, 0.57f, 0.68f, 1.0f);
    private static readonly Color ClassicGoldAccent = new(0.98f, 0.82f, 0.36f, 1.0f);

    private static readonly Color ClassicAccentOff = new(0.52f, 0.58f, 0.67f, 1.0f);
    private static readonly Color ClassicAccentAdvisor = new(0.22f, 0.74f, 0.97f, 1.0f);
    private static readonly Color ClassicAccentCombat = new(0.96f, 0.62f, 0.09f, 1.0f);
    private static readonly Color ClassicAccentFull = new(0.09f, 0.76f, 0.52f, 1.0f);
    private static readonly Color ClassicAccentDanger = new(0.96f, 0.36f, 0.42f, 1.0f);

    // --- Spire (Card Reward / Rewards screen art style) palette ---
    // Colors sampled directly from reward_banner.png, reward_item_button.png, reward_skip_button.png,
    // and rewards_screen.tscn / card_reward_selection_screen.tscn.
    private static readonly Color SpirePanelBg = new(0.165f, 0.145f, 0.125f, 0.96f);       // darkened parchment backing
    private static readonly Color SpirePanelBorder = new(0.530f, 0.440f, 0.330f, 0.92f);   // warm parchment rim
    private static readonly Color SpireHeaderBg = new(0.605f, 0.505f, 0.388f, 0.96f);      // reward_banner fallback
    private static readonly Color SpireHeaderDragBg = new(0.700f, 0.590f, 0.445f, 0.98f);
    private static readonly Color SpireSurfaceBg = new(0.115f, 0.105f, 0.095f, 0.88f);     // recessed reward well
    private static readonly Color SpireSurfaceBorder = new(0.390f, 0.330f, 0.255f, 0.65f);

    private static readonly Color SpireClickableBg = new(0.212f, 0.445f, 0.482f, 0.96f);   // reward_skip_button teal
    private static readonly Color SpireClickableBorder = new(0.365f, 0.715f, 0.760f, 0.96f);
    private static readonly Color SpireClickableOffBg = new(0.125f, 0.220f, 0.242f, 0.92f);
    private static readonly Color SpireClickableOffBorder = new(0.250f, 0.430f, 0.465f, 0.72f);
    private static readonly Color SpireStepBg = new(0.420f, 0.310f, 0.125f, 0.96f);        // gilded bronze CTA
    private static readonly Color SpireStepBorder = new(0.937f, 0.784f, 0.318f, 0.98f);
    private static readonly Color SpireInfoBg = new(0.110f, 0.100f, 0.092f, 0.84f);        // dark parchment well
    private static readonly Color SpireInfoBorder = new(0.345f, 0.295f, 0.230f, 0.56f);
    private static readonly Color SpireDisabledBg = new(0.170f, 0.175f, 0.175f, 0.78f);
    private static readonly Color SpireDisabledBorder = new(0.320f, 0.335f, 0.335f, 0.55f);

    private static readonly Color SpireTextPrimary = new(1.000f, 0.965f, 0.886f, 1.0f);    // #FFF6E2 (StsColors.cream)
    private static readonly Color SpireTextSecondary = new(0.875f, 0.845f, 0.770f, 1.0f);  // warm parchment mist
    private static readonly Color SpireTextMuted = new(0.690f, 0.640f, 0.565f, 1.0f);      // muted sand
    private static readonly Color SpireGoldAccent = new(0.937f, 0.784f, 0.318f, 1.0f);     // #EFC851 (StsColors.gold)
    private static readonly Color SpireTealOutline = new(0.122f, 0.251f, 0.271f, 0.95f);   // card_reward_alternative_button outline
    private static readonly Color SpireBannerOutline = new(0.290f, 0.235f, 0.165f, 0.92f); // common_banner.tscn outline
    private static readonly Color SpireTextShadow = new(0.00f, 0.00f, 0.00f, 0.35f);

    private static readonly Color SpireAccentOff = new(0.64f, 0.63f, 0.60f, 1.0f);
    private static readonly Color SpireAccentAdvisor = new(0.36f, 0.84f, 0.89f, 1.0f);
    private static readonly Color SpireAccentCombat = new(0.96f, 0.66f, 0.22f, 1.0f);
    private static readonly Color SpireAccentFull = new(0.32f, 0.84f, 0.56f, 1.0f);
    private static readonly Color SpireAccentDanger = new(0.96f, 0.38f, 0.36f, 1.0f);

    private const string RewardPanelTexturePath = "res://images/ui/reward_screen/reward_panel.png";
    private const string RewardBannerTexturePath = "res://images/ui/reward_screen/reward_banner.png";
    private const string RewardItemButtonPath = "res://images/ui/reward_screen/reward_item_button.png";
    private const string RewardSkipButtonPath = "res://images/ui/reward_screen/reward_skip_button.png";
    private const string KreonRegularPath = "res://themes/kreon_regular_shared.tres";
    private const string KreonBoldPath = "res://themes/kreon_bold_shared.tres";

    private static bool _rewardAssetsLoaded;
    private static Texture2D? _rewardPanelTex;
    private static Texture2D? _rewardBannerTex;
    private static Texture2D? _rewardItemTex;
    private static bool _rewardItemScaled;
    private static Texture2D? _rewardSkipTex;
    private static bool _rewardSkipScaled;
    private static readonly Dictionary<string, (Font? Regular, Font? Bold)> FontCache = new(StringComparer.Ordinal);
    private static readonly Dictionary<string, Theme> SpireThemeCache = new(StringComparer.Ordinal);

    private static bool IsSpire(HudStyle style) => style == HudStyle.Spire;

    public static Color GetTextPrimary(HudStyle style) => IsSpire(style) ? SpireTextPrimary : ClassicTextPrimary;
    public static Color GetTextSecondary(HudStyle style) => IsSpire(style) ? SpireTextSecondary : ClassicTextSecondary;
    public static Color GetTextMuted(HudStyle style) => IsSpire(style) ? SpireTextMuted : ClassicTextMuted;
    public static Color GetGoldAccent(HudStyle style) => IsSpire(style) ? SpireGoldAccent : ClassicGoldAccent;
    public static Color GetDangerColor(HudStyle style) => IsSpire(style) ? SpireAccentDanger : ClassicAccentDanger;
    public static Color GetAdvisorColor(HudStyle style) => IsSpire(style) ? SpireAccentAdvisor : ClassicAccentAdvisor;

    public static Color GetHeaderTitleColor(HudStyle style) => IsSpire(style) ? SpireTextPrimary : ClassicTextPrimary;
    public static Color GetGripColor(HudStyle style) => IsSpire(style) ? new Color(0.95f, 0.89f, 0.76f, 0.90f) : ClassicTextMuted;
    public static Color GetRecHeadingColor(HudStyle style) => IsSpire(style) ? SpireGoldAccent : ClassicTextMuted;
    public static Color GetRecHintColor(HudStyle style) => IsSpire(style) ? new Color(0.68f, 0.84f, 0.84f, 0.92f) : new Color(0.45f, 0.56f, 0.72f, 0.85f);
    public static Color GetFooterColor(HudStyle style) => IsSpire(style) ? new Color(0.68f, 0.63f, 0.55f, 0.88f) : new Color(0.45f, 0.52f, 0.64f, 0.82f);

    public static bool HasRewardBannerTexture
    {
        get
        {
            EnsureRewardAssetsLoaded();
            return _rewardBannerTex != null;
        }
    }

    public static Texture2D? GetRewardPanelTexture()
    {
        EnsureRewardAssetsLoaded();
        return _rewardPanelTex;
    }

    public static StyleBox CreateBodyWellStyle(HudStyle style)
    {
        if (!IsSpire(style))
        {
            return new StyleBoxEmpty();
        }
        EnsureRewardAssetsLoaded();
        if (_rewardPanelTex != null)
        {
            return new StyleBoxEmpty
            {
                ContentMarginTop = 4
            };
        }
        return CreateCardStyle(
            style,
            bg: new Color(0.115f, 0.105f, 0.095f, 0.94f),
            border: new Color(0.32f, 0.27f, 0.21f, 0.65f),
            radius: 6,
            padX: 0,
            padY: 0);
    }

    public static (int Left, int Right, int Top, int Bottom) GetBodyMargins(HudStyle style) =>
        IsSpire(style) ? (10, 10, 10, 10) : (10, 10, 8, 9);

    public static Color GetModeAccent(AiModMode mode, HudStyle style) => IsSpire(style)
        ? mode switch
        {
            AiModMode.Advisor => SpireAccentAdvisor,
            AiModMode.AutoCombat => SpireAccentCombat,
            AiModMode.AutoFullRun => SpireAccentFull,
            _ => SpireAccentOff
        }
        : mode switch
        {
            AiModMode.Advisor => ClassicAccentAdvisor,
            AiModMode.AutoCombat => ClassicAccentCombat,
            AiModMode.AutoFullRun => ClassicAccentFull,
            _ => ClassicAccentOff
        };

    private static bool RedRises(string language) => language is "zhs" or "zht" or "jpn" or "kor";

    /// <summary>Color of a rise or fall, following the stock market convention of the HUD language.</summary>
    public static Color GetChangeColor(float change, string language, HudStyle style)
    {
        Color danger = GetDangerColor(style);
        Color full = IsSpire(style) ? SpireAccentFull : ClassicAccentFull;
        Color advisor = GetAdvisorColor(style);

        bool redRises = RedRises(language);
        if (change > 0f)
        {
            return redRises ? danger : full;
        }
        if (!redRises)
        {
            return danger;
        }
        return language == "kor" ? advisor : full;
    }

    /// <summary>Good/bad color of a 0..1 ratio (win rate, remaining HP), in the language's rise/fall colors.</summary>
    public static Color GetWinRateColor(float winProb, string language, HudStyle style)
    {
        if (winProb >= 0.62f) return GetChangeColor(1f, language, style);
        if (winProb >= 0.38f) return GetGoldAccent(style);
        return GetChangeColor(-1f, language, style);
    }

    public static Color GetValueColor(float value, string language, HudStyle style)
    {
        if (value >= 0.25f) return GetChangeColor(1f, language, style);
        if (value <= -0.25f) return GetChangeColor(-1f, language, style);
        // Korea's falling color is the usual neutral blue, so its middle band needs another one.
        return language == "kor" ? GetGoldAccent(style) : GetAdvisorColor(style);
    }

    public static Theme? GetPanelTheme(HudStyle style, string language)
    {
        if (!IsSpire(style))
        {
            return null;
        }
        if (SpireThemeCache.TryGetValue(language, out Theme? cached))
        {
            return cached;
        }

        (Font? regular, Font? bold) = GetSpireFonts(language);
        var theme = new Theme();
        if (regular != null)
        {
            theme.DefaultFont = regular;
            theme.SetFont("font", "Label", regular);
        }
        if (bold != null)
        {
            theme.SetFont("font", "Button", bold);
        }
        theme.SetColor("font_shadow_color", "Label", SpireTextShadow);
        theme.SetConstant("shadow_offset_x", "Label", 1);
        theme.SetConstant("shadow_offset_y", "Label", 2);
        theme.SetColor("font_outline_color", "Button", SpireTealOutline);
        theme.SetConstant("outline_size", "Button", 2);

        SpireThemeCache[language] = theme;
        return theme;
    }

    public static void ApplyLabelEmphasis(
        Label label,
        HudStyle style,
        string language,
        bool bold,
        int outlineSize = 0,
        bool bannerTone = false)
    {
        if (!IsSpire(style))
        {
            label.RemoveThemeFontOverride("font");
            label.RemoveThemeColorOverride("font_outline_color");
            label.RemoveThemeConstantOverride("outline_size");
            label.RemoveThemeColorOverride("font_shadow_color");
            label.RemoveThemeConstantOverride("shadow_offset_x");
            label.RemoveThemeConstantOverride("shadow_offset_y");
            return;
        }

        (Font? regular, Font? boldFont) = GetSpireFonts(language);
        Font? chosen = bold ? (boldFont ?? regular) : regular;
        if (chosen != null)
        {
            label.AddThemeFontOverride("font", chosen);
        }
        else
        {
            label.RemoveThemeFontOverride("font");
        }

        if (outlineSize > 0)
        {
            label.AddThemeColorOverride("font_outline_color", bannerTone ? SpireBannerOutline : SpireTealOutline);
            label.AddThemeConstantOverride("outline_size", outlineSize);
        }
        else
        {
            label.RemoveThemeColorOverride("font_outline_color");
            label.RemoveThemeConstantOverride("outline_size");
        }

        label.AddThemeColorOverride("font_shadow_color", SpireTextShadow);
        label.AddThemeConstantOverride("shadow_offset_x", 1);
        label.AddThemeConstantOverride("shadow_offset_y", 2);
    }

    /// <summary>How far above the panel rectangle its visible bottom edge is drawn.</summary>
    public static float GetPanelBottomInset(HudStyle style, float panelHeight) =>
        // reward_panel.png is stretched over the panel; 44 of its 1435 rows, mostly shadow, lie below
        // the middle of the torn bottom edge.
        IsSpire(style) && _rewardPanelTex != null ? panelHeight * 44f / 1435f : 0f;

    public static StyleBox CreateMainPanelStyle(HudStyle style, Color modeAccent, bool isDragging, bool isCollapsed)
    {
        if (!IsSpire(style))
        {
            Color border = isDragging
                ? ClassicPanelBorderDrag
                : new Color(
                    Mathf.Lerp(ClassicPanelBorder.R, modeAccent.R, 0.38f),
                    Mathf.Lerp(ClassicPanelBorder.G, modeAccent.G, 0.38f),
                    Mathf.Lerp(ClassicPanelBorder.B, modeAccent.B, 0.38f),
                    0.86f);

            var classic = new StyleBoxFlat
            {
                BgColor = ClassicPanelBg,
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
            classic.SetBorderWidthAll(isDragging ? 2 : 1);
            classic.SetCornerRadiusAll(12);
            return classic;
        }

        // When collapsed, the parchment ribbon header stands cleanly on its own without squashing the tall panel art.
        if (isCollapsed)
        {
            return new StyleBoxEmpty();
        }

        EnsureRewardAssetsLoaded();
        if (_rewardPanelTex != null)
        {
            // Outer layer: full-brightness reward_panel.png forms the hand-drawn torn border,
            // matching RewardsScreen's Background around the darkened RewardContainerMask inside.
            Color modulate = isDragging
                ? new Color(1.08f, 1.03f, 0.92f, 1.00f)
                : new Color(0.96f, 0.94f, 0.91f, 0.98f);

            return new StyleBoxTexture
            {
                Texture = _rewardPanelTex,
                ContentMarginLeft = 12,
                ContentMarginTop = 4,
                ContentMarginRight = 12,
                ContentMarginBottom = 12,
                ModulateColor = modulate
            };
        }

        Color fallbackBorder = isDragging ? SpireGoldAccent : SpirePanelBorder;
        var fallback = new StyleBoxFlat
        {
            BgColor = new Color(0.56f, 0.47f, 0.36f, 0.96f),
            BorderColor = fallbackBorder,
            AntiAliasing = true,
            ShadowColor = new Color(0f, 0f, 0f, isDragging ? 0.65f : 0.50f),
            ShadowSize = isDragging ? 18 : 12,
            ShadowOffset = isDragging ? new Vector2(0, 7) : new Vector2(0, 4),
            ContentMarginLeft = 10,
            ContentMarginRight = 10,
            ContentMarginTop = 6,
            ContentMarginBottom = 10
        };
        fallback.SetBorderWidthAll(2);
        fallback.SetCornerRadiusAll(8);
        return fallback;
    }

    public readonly record struct RibbonBannerMetrics(
        float ExpandLeft,
        float ExpandRight,
        float ExpandTop,
        float ExpandBottom,
        int PadLeft,
        int PadRight,
        int PadTop,
        int PadBottom,
        float MinHeight);

    public static RibbonBannerMetrics GetRibbonBannerMetrics(bool isCollapsed) => new(
        ExpandLeft: isCollapsed ? 14f : 24f,
        ExpandRight: isCollapsed ? 14f : 24f,
        ExpandTop: 8f,
        ExpandBottom: 6f,
        PadLeft: isCollapsed ? 18 : 22,
        PadRight: isCollapsed ? 22 : 26,
        PadTop: 4,
        PadBottom: 6,
        MinHeight: 50f);

    /// <summary>
    /// Evaluates the measured centerline Y (in <paramref name="headerRow"/> local coordinates) and tangent
    /// angle of <c>reward_banner.png</c> at horizontal center <paramref name="childCenterXInRow"/>.
    /// </summary>
    public static (float CenterYInRow, float AngleRadians) EvaluateRibbonCurve(
        float childCenterXInRow,
        Vector2 headerPanelSize,
        bool isCollapsed)
    {
        RibbonBannerMetrics m = GetRibbonBannerMetrics(isCollapsed);
        float bannerW = MathF.Max(1f, headerPanelSize.X + m.ExpandLeft + m.ExpandRight);
        float bannerH = MathF.Max(1f, headerPanelSize.Y + m.ExpandTop + m.ExpandBottom);
        float childCenterXInHeader = m.PadLeft + childCenterXInRow;
        float u = Math.Clamp((childCenterXInHeader + m.ExpandLeft) / bannerW, 0.12f, 0.88f);
        float du = u - 0.5f;

        // Measured parabola on reward_banner.png (1499x270) main ribbon face u in [0.16..0.84].
        const float c0 = 0.3144f;
        const float c2 = 0.8672f;
        float yNorm = c0 + c2 * du * du;
        float centerYInHeader = -m.ExpandTop + yNorm * bannerH;
        float centerYInRow = centerYInHeader - m.PadTop;

        float slope = 2f * c2 * du * (bannerH / bannerW);
        float angle = MathF.Atan(slope);
        return (centerYInRow, angle);
    }

    /// <summary>
    /// Evaluates the measured center point (in <c>_headerOverlay</c> local coordinates, matching
    /// <c>_headerRow</c>'s origin) and tangent slope of the right ribbon tail ("ear") in <c>reward_banner.png</c>.
    /// </summary>
    public static (Vector2 CenterInRow, float AngleRadians) EvaluateRibbonRightEar(
        Vector2 headerPanelSize,
        bool isCollapsed)
    {
        RibbonBannerMetrics m = GetRibbonBannerMetrics(isCollapsed);
        float bannerW = MathF.Max(1f, headerPanelSize.X + m.ExpandLeft + m.ExpandRight);
        float bannerH = MathF.Max(1f, headerPanelSize.Y + m.ExpandTop + m.ExpandBottom);

        // Measured right ear span u in [0.90..0.96]: center at u=0.932, y/H=0.628, dy_norm/du=+0.75.
        const float earU = 0.932f;
        const float earYNorm = 0.628f;
        const float earSlopeNorm = 0.75f;

        float centerXInHeader = -m.ExpandLeft + earU * bannerW;
        float centerYInHeader = -m.ExpandTop + earYNorm * bannerH;
        float angle = MathF.Atan(earSlopeNorm * (bannerH / bannerW));
        return (new Vector2(centerXInHeader - m.PadLeft, centerYInHeader - m.PadTop), angle);
    }

    public static StyleBox CreateHeaderStyle(HudStyle style, bool isDragging, bool isCollapsed)
    {
        if (!IsSpire(style))
        {
            return new StyleBoxFlat
            {
                BgColor = isDragging ? ClassicHeaderDragBg : ClassicHeaderBg,
                BorderColor = ClassicDividerColor,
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
        }

        EnsureRewardAssetsLoaded();
        if (_rewardBannerTex != null)
        {
            RibbonBannerMetrics m = GetRibbonBannerMetrics(isCollapsed);
            return new StyleBoxTexture
            {
                Texture = _rewardBannerTex,
                ExpandMarginLeft = m.ExpandLeft,
                ExpandMarginRight = m.ExpandRight,
                ExpandMarginTop = m.ExpandTop,
                ExpandMarginBottom = m.ExpandBottom,
                ContentMarginLeft = m.PadLeft,
                ContentMarginRight = m.PadRight,
                ContentMarginTop = m.PadTop,
                ContentMarginBottom = m.PadBottom,
                ModulateColor = isDragging
                    ? new Color(1.12f, 1.06f, 0.92f, 1.0f)
                    : new Color(0.98f, 0.96f, 0.93f, 0.99f)
            };
        }

        return new StyleBoxFlat
        {
            BgColor = isDragging ? SpireHeaderDragBg : SpireHeaderBg,
            BorderColor = SpireBannerOutline,
            BorderWidthBottom = 2,
            CornerRadiusTopLeft = 6,
            CornerRadiusTopRight = 6,
            CornerRadiusBottomLeft = 6,
            CornerRadiusBottomRight = 6,
            AntiAliasing = true,
            ContentMarginLeft = 10,
            ContentMarginRight = 6,
            ContentMarginTop = 7,
            ContentMarginBottom = 7
        };
    }

    public static StyleBoxFlat CreateStatusDotStyle(HudStyle style, Color color)
    {
        if (!IsSpire(style))
        {
            var classic = new StyleBoxFlat
            {
                BgColor = color,
                AntiAliasing = true,
                ShadowColor = new Color(color.R, color.G, color.B, 0.55f),
                ShadowSize = 4
            };
            classic.SetCornerRadiusAll(5);
            return classic;
        }

        var gem = new StyleBoxFlat
        {
            BgColor = color,
            BorderColor = SpireBannerOutline,
            AntiAliasing = true,
            ShadowColor = new Color(0f, 0f, 0f, 0.45f),
            ShadowSize = 3
        };
        gem.SetBorderWidthAll(1);
        gem.SetCornerRadiusAll(4);
        return gem;
    }

    public static StyleBox CreatePillStyle(HudStyle style, Color accent, float bgAlpha = 0.20f, float borderAlpha = 0.65f, int radius = 6)
    {
        if (!IsSpire(style))
        {
            var classic = new StyleBoxFlat
            {
                BgColor = new Color(accent.R, accent.G, accent.B, bgAlpha),
                BorderColor = new Color(accent.R, accent.G, accent.B, borderAlpha),
                AntiAliasing = true,
                ContentMarginLeft = 7,
                ContentMarginRight = 7,
                ContentMarginTop = 2,
                ContentMarginBottom = 2
            };
            classic.SetBorderWidthAll(1);
            classic.SetCornerRadiusAll(radius);
            return classic;
        }

        // Subtle parchment-stamped title area so the mode reads like native text painted onto the ribbon.
        var stamp = new StyleBoxFlat
        {
            BgColor = new Color(0.24f, 0.17f, 0.10f, 0.24f),
            BorderColor = new Color(0.32f, 0.24f, 0.15f, 0.36f),
            AntiAliasing = true,
            ContentMarginLeft = 6,
            ContentMarginRight = 6,
            ContentMarginTop = 1,
            ContentMarginBottom = 1
        };
        stamp.SetBorderWidthAll(1);
        stamp.SetCornerRadiusAll(5);
        return stamp;
    }

    public static StyleBoxFlat CreateModeSwitcherStyle(HudStyle style) => IsSpire(style)
        ? CreateCardStyle(
            style,
            bg: new Color(0.105f, 0.095f, 0.088f, 0.78f),
            border: new Color(0.365f, 0.310f, 0.240f, 0.58f),
            radius: 6,
            padX: 3,
            padY: 3)
        : CreateCardStyle(
            style,
            bg: new Color(0.045f, 0.058f, 0.095f, 0.90f),
            border: new Color(0.20f, 0.26f, 0.38f, 0.50f),
            radius: 8,
            padX: 3,
            padY: 3);

    public static StyleBoxFlat CreateCardStyle(
        HudStyle style,
        Color? bg = null,
        Color? border = null,
        int radius = 8,
        int padX = 8,
        int padY = 6,
        int borderWidth = 1)
    {
        bool spire = IsSpire(style);
        var box = new StyleBoxFlat
        {
            BgColor = bg ?? (spire ? SpireSurfaceBg : ClassicSurfaceBg),
            BorderColor = border ?? (spire ? SpireSurfaceBorder : ClassicSurfaceBorder),
            AntiAliasing = true,
            ContentMarginLeft = padX,
            ContentMarginRight = padX,
            ContentMarginTop = padY,
            ContentMarginBottom = padY
        };
        box.SetBorderWidthAll(borderWidth);
        box.SetCornerRadiusAll(radius);
        return box;
    }

    public static StyleBoxFlat CreateInfoStyle(HudStyle style, int radius, int padX, int padY) => IsSpire(style)
        ? CreateCardStyle(style, SpireInfoBg, SpireInfoBorder, radius, padX, padY)
        : CreateCardStyle(style, ClassicInfoBg, Colors.Transparent, radius, padX, padY);

    public static StyleBoxFlat CreateBannerStyle(HudStyle style, bool isError)
    {
        if (!IsSpire(style))
        {
            Color bg = isError
                ? new Color(0.32f, 0.08f, 0.11f, 0.90f)
                : new Color(0.28f, 0.21f, 0.06f, 0.88f);
            Color border = isError
                ? new Color(0.96f, 0.36f, 0.42f, 0.88f)
                : new Color(0.96f, 0.74f, 0.22f, 0.80f);
            return CreateCardStyle(style, bg, border, radius: 6, padX: 8, padY: 4);
        }

        Color sBg = isError
            ? new Color(0.28f, 0.09f, 0.09f, 0.92f)
            : new Color(0.26f, 0.19f, 0.08f, 0.92f);
        Color sBorder = isError
            ? new Color(0.90f, 0.36f, 0.36f, 0.92f)
            : new Color(0.90f, 0.74f, 0.30f, 0.90f);
        return CreateCardStyle(style, sBg, sBorder, radius: 6, padX: 8, padY: 5);
    }

    public static Color GetBannerTextColor(HudStyle style, bool isError) => IsSpire(style)
        ? (isError ? new Color(1.00f, 0.88f, 0.86f) : new Color(1.00f, 0.94f, 0.74f))
        : (isError ? new Color(1.00f, 0.84f, 0.86f) : new Color(1.00f, 0.93f, 0.68f));

    public static void ApplyHeaderButtonStyle(Button button, HudStyle style, int fontSize = 10, int padX = 5, int padY = 2)
    {
        if (!IsSpire(style))
        {
            button.RemoveThemeColorOverride("font_outline_color");
            button.RemoveThemeConstantOverride("outline_size");
            ApplyButtonTheme(
                button,
                style,
                bg: ClassicClickableBg,
                border: ClassicClickableBorder,
                fontColor: ClassicTextPrimary,
                fontSize: fontSize,
                radius: 5,
                padX: padX,
                padY: padY);
            return;
        }

        // Soft parchment-ink button that sits natively on the ribbon without harsh dark boxes.
        ApplyRibbonButtonTheme(
            button,
            normalBg: new Color(0.28f, 0.20f, 0.12f, 0.22f),
            normalBorder: new Color(0.32f, 0.24f, 0.15f, 0.36f),
            hoverBg: new Color(0.34f, 0.24f, 0.13f, 0.50f),
            hoverBorder: new Color(0.94f, 0.78f, 0.32f, 0.85f),
            pressedBg: new Color(0.22f, 0.15f, 0.09f, 0.56f),
            fontSize: fontSize,
            radius: 5,
            padX: padX,
            padY: padY);
    }

    public static void ApplyCollapseButtonStyle(Button button, HudStyle style)
    {
        if (!IsSpire(style))
        {
            button.RemoveThemeColorOverride("font_outline_color");
            button.RemoveThemeConstantOverride("outline_size");
            ApplyButtonTheme(
                button,
                style,
                bg: ClassicClickableBg,
                border: ClassicClickableBorder,
                fontColor: ClassicTextPrimary,
                fontSize: 12,
                radius: 5,
                padX: 4,
                padY: 1);
            return;
        }

        // Round parchment clasp pinned onto the right ribbon ear.
        ApplyRibbonButtonTheme(
            button,
            normalBg: new Color(0.26f, 0.18f, 0.11f, 0.42f),
            normalBorder: new Color(0.36f, 0.27f, 0.16f, 0.68f),
            hoverBg: new Color(0.38f, 0.27f, 0.14f, 0.72f),
            hoverBorder: new Color(0.96f, 0.82f, 0.38f, 0.96f),
            pressedBg: new Color(0.20f, 0.14f, 0.08f, 0.78f),
            fontSize: 12,
            radius: 10,
            padX: 3,
            padY: 0);
    }

    private static void ApplyRibbonButtonTheme(
        Button button,
        Color normalBg,
        Color normalBorder,
        Color hoverBg,
        Color hoverBorder,
        Color pressedBg,
        int fontSize,
        int radius,
        int padX,
        int padY)
    {
        static StyleBoxFlat MakeBox(Color bg, Color border, int r, int px, int py)
        {
            var b = new StyleBoxFlat
            {
                BgColor = bg,
                BorderColor = border,
                AntiAliasing = true,
                ContentMarginLeft = px,
                ContentMarginRight = px,
                ContentMarginTop = py,
                ContentMarginBottom = py
            };
            b.SetBorderWidthAll(1);
            b.SetCornerRadiusAll(r);
            return b;
        }

        button.FocusMode = Control.FocusModeEnum.None;
        button.MouseDefaultCursorShape = Control.CursorShape.PointingHand;

        button.AddThemeStyleboxOverride("normal", MakeBox(normalBg, normalBorder, radius, padX, padY));
        button.AddThemeStyleboxOverride("hover", MakeBox(hoverBg, hoverBorder, radius, padX, padY));
        button.AddThemeStyleboxOverride("pressed", MakeBox(pressedBg, hoverBorder, radius, padX, padY));
        button.AddThemeStyleboxOverride("disabled", MakeBox(new Color(0.24f, 0.20f, 0.16f, 0.22f), normalBorder, radius, padX, padY));
        button.AddThemeStyleboxOverride("focus", new StyleBoxEmpty());

        button.AddThemeFontSizeOverride("font_size", fontSize);
        button.AddThemeColorOverride("font_color", SpireTextPrimary);
        button.AddThemeColorOverride("font_hover_color", new Color(1.00f, 0.98f, 0.88f, 1.0f));
        button.AddThemeColorOverride("font_pressed_color", SpireGoldAccent);
        button.AddThemeColorOverride("font_disabled_color", SpireTextMuted);
        button.AddThemeColorOverride("font_outline_color", SpireBannerOutline);
        button.AddThemeConstantOverride("outline_size", 3);
    }

    public static void ApplyStepButtonStyle(Button button, HudStyle style)
    {
        if (!IsSpire(style))
        {
            ApplyButtonTheme(
                button,
                style,
                bg: ClassicStepBg,
                border: ClassicStepBorder,
                fontColor: ClassicTextPrimary,
                fontSize: 11,
                radius: 7,
                padX: 8,
                padY: 5);
            return;
        }

        // Gilded pointed-hex reward button for the primary Step CTA.
        ApplySkipTextureButtonTheme(
            button,
            normalModulate: new Color(1.22f, 0.96f, 0.46f, 0.98f),
            hoverModulate: new Color(1.38f, 1.10f, 0.58f, 1.00f),
            pressedModulate: new Color(0.98f, 0.76f, 0.36f, 1.00f),
            fallbackBg: SpireStepBg,
            fallbackBorder: SpireStepBorder,
            fontColor: SpireTextPrimary,
            fontSize: 11,
            padX: 11,
            padY: 5);
    }

    public static void ApplyToolbarButtonStyle(Button button, HudStyle style)
    {
        if (!IsSpire(style))
        {
            ApplyButtonTheme(
                button,
                style,
                bg: ClassicClickableBg,
                border: ClassicClickableBorder,
                fontColor: ClassicTextPrimary,
                fontSize: 11,
                radius: 7,
                padX: 6,
                padY: 5);
            return;
        }

        ApplySkipTextureButtonTheme(
            button,
            normalModulate: new Color(0.92f, 0.96f, 0.96f, 0.96f),
            hoverModulate: new Color(1.16f, 1.20f, 1.20f, 1.00f),
            pressedModulate: new Color(0.76f, 0.80f, 0.82f, 1.00f),
            fallbackBg: SpireClickableBg,
            fallbackBorder: SpireClickableBorder,
            fontColor: SpireTextPrimary,
            fontSize: 11,
            padX: 8,
            padY: 5);
    }

    public static void ApplyToggleStyle(Button button, bool on, HudStyle style)
    {
        if (!IsSpire(style))
        {
            ApplyButtonTheme(
                button,
                style,
                bg: on ? ClassicClickableBg : ClassicClickableOffBg,
                border: on ? ClassicClickableBorder : ClassicClickableOffBorder,
                fontColor: on ? ClassicTextPrimary : ClassicTextSecondary,
                fontSize: 11,
                radius: 7,
                padX: 6,
                padY: 5);
            return;
        }

        ApplySkipTextureButtonTheme(
            button,
            normalModulate: on
                ? new Color(0.96f, 1.00f, 1.00f, 0.98f)
                : new Color(0.54f, 0.57f, 0.59f, 0.88f),
            hoverModulate: on
                ? new Color(1.18f, 1.22f, 1.22f, 1.00f)
                : new Color(0.76f, 0.82f, 0.84f, 0.96f),
            pressedModulate: new Color(0.68f, 0.72f, 0.74f, 1.00f),
            fallbackBg: on ? SpireClickableBg : SpireClickableOffBg,
            fallbackBorder: on ? SpireClickableBorder : SpireClickableOffBorder,
            fontColor: on ? SpireTextPrimary : SpireTextSecondary,
            fontSize: 11,
            padX: 8,
            padY: 5);
    }

    public static StyleBoxFlat CreateButtonBox(
        HudStyle style,
        Color bg,
        Color border,
        int radius = 7,
        int padX = 8,
        int padY = 5,
        int borderWidth = 1)
    {
        bool spire = IsSpire(style);
        var box = new StyleBoxFlat
        {
            BgColor = bg,
            BorderColor = border,
            CornerDetail = spire ? 1 : 8,
            AntiAliasing = true,
            ContentMarginLeft = padX,
            ContentMarginRight = padX,
            ContentMarginTop = padY,
            ContentMarginBottom = padY
        };
        if (spire)
        {
            box.ShadowColor = new Color(0f, 0f, 0f, 0.28f);
            box.ShadowSize = 2;
            box.ShadowOffset = new Vector2(0, 1);
        }
        box.SetBorderWidthAll(borderWidth);
        box.SetCornerRadiusAll(spire ? Math.Min(radius, 6) : radius);
        return box;
    }

    public static void ApplyButtonTheme(
        Button button,
        HudStyle style,
        Color bg,
        Color border,
        Color fontColor,
        int fontSize = 12,
        int radius = 7,
        int padX = 8,
        int padY = 5,
        int borderWidth = 1)
    {
        Color hoverBg = bg.Lightened(0.14f);
        hoverBg.A = Mathf.Min(1f, bg.A + 0.10f);
        Color hoverBorder = border.Lightened(0.18f);
        hoverBorder.A = Mathf.Min(1f, border.A + 0.15f);

        Color pressedBg = bg.Darkened(0.12f);
        pressedBg.A = Mathf.Min(1f, bg.A + 0.12f);

        bool spire = IsSpire(style);
        Color disabledBg = spire ? SpireDisabledBg : ClassicDisabledBg;
        Color disabledBorder = spire ? SpireDisabledBorder : ClassicDisabledBorder;
        Color primary = GetTextPrimary(style);
        Color muted = GetTextMuted(style);

        button.FocusMode = Control.FocusModeEnum.None;
        button.MouseDefaultCursorShape = Control.CursorShape.PointingHand;

        button.AddThemeStyleboxOverride("normal", CreateButtonBox(style, bg, border, radius, padX, padY, borderWidth));
        button.AddThemeStyleboxOverride("hover", CreateButtonBox(style, hoverBg, hoverBorder, radius, padX, padY, borderWidth));
        button.AddThemeStyleboxOverride("pressed", CreateButtonBox(style, pressedBg, border, radius, padX, padY, borderWidth));
        button.AddThemeStyleboxOverride("disabled", CreateButtonBox(style, disabledBg, disabledBorder, radius, padX, padY, 1));
        button.AddThemeStyleboxOverride("focus", new StyleBoxEmpty());

        button.AddThemeFontSizeOverride("font_size", fontSize);
        button.AddThemeColorOverride("font_color", fontColor);
        button.AddThemeColorOverride("font_hover_color", primary);
        button.AddThemeColorOverride("font_pressed_color", primary);
        button.AddThemeColorOverride("font_disabled_color", muted);
    }

    public static void ApplySegmentedModeStyle(Button button, AiModMode mode, bool active, HudStyle style)
    {
        Color accent = GetModeAccent(mode, style);
        if (!IsSpire(style))
        {
            if (active)
            {
                ApplyButtonTheme(
                    button,
                    style,
                    bg: new Color(accent.R, accent.G, accent.B, 0.28f),
                    border: new Color(accent.R, accent.G, accent.B, 0.90f),
                    fontColor: ClassicTextPrimary,
                    fontSize: 11,
                    radius: 6,
                    padX: 4,
                    padY: 5);
            }
            else
            {
                ApplyButtonTheme(
                    button,
                    style,
                    bg: ClassicClickableOffBg,
                    border: ClassicClickableOffBorder,
                    fontColor: ClassicTextSecondary,
                    fontSize: 11,
                    radius: 6,
                    padX: 4,
                    padY: 5);
            }
            return;
        }

        Color activeMod = mode switch
        {
            AiModMode.Advisor => new Color(0.95f, 1.12f, 1.16f, 1.00f),
            AiModMode.AutoCombat => new Color(1.30f, 0.88f, 0.36f, 1.00f),
            AiModMode.AutoFullRun => new Color(0.76f, 1.16f, 0.78f, 1.00f),
            _ => new Color(0.84f, 0.82f, 0.78f, 0.96f)
        };
        Color normalMod = active ? activeMod : new Color(0.50f, 0.53f, 0.55f, 0.86f);
        Color hoverMod = active
            ? new Color(Mathf.Min(1.45f, activeMod.R + 0.14f), Mathf.Min(1.45f, activeMod.G + 0.14f), Mathf.Min(1.45f, activeMod.B + 0.14f), 1f)
            : new Color(0.76f, 0.82f, 0.84f, 0.96f);

        ApplySkipTextureButtonTheme(
            button,
            normalModulate: normalMod,
            hoverModulate: hoverMod,
            pressedModulate: new Color(normalMod.R * 0.84f, normalMod.G * 0.84f, normalMod.B * 0.84f, 1f),
            fallbackBg: active
                ? new Color(Mathf.Lerp(0.14f, accent.R, 0.34f), Mathf.Lerp(0.15f, accent.G, 0.34f), Mathf.Lerp(0.15f, accent.B, 0.34f), 0.95f)
                : SpireClickableOffBg,
            fallbackBorder: active ? accent : SpireClickableOffBorder,
            fontColor: active ? SpireTextPrimary : SpireTextSecondary,
            fontSize: 11,
            padX: 6,
            padY: 5);
    }

    public static void ApplyActionRowStyle(PanelContainer row, bool isTop, bool isHovered, HudStyle style)
    {
        if (!IsSpire(style))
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
                bg = isHovered ? ClassicClickableBg : ClassicClickableOffBg;
                border = isHovered ? ClassicClickableBorder : ClassicClickableOffBorder;
            }

            row.AddThemeStyleboxOverride("panel", CreateCardStyle(style, bg, border, radius: 7, padX: 8, padY: 5));
            return;
        }

        EnsureRewardAssetsLoaded();
        if (_rewardItemTex != null)
        {
            // Directly mirrors NRewardButton's teal gloss bar (v=0.8 idle -> v=1.05 hover); #1 shifts to warm gold.
            Color mod = isTop
                ? (isHovered ? new Color(1.36f, 1.06f, 0.50f, 1.00f) : new Color(1.18f, 0.90f, 0.40f, 0.98f))
                : (isHovered ? new Color(1.06f, 1.10f, 1.10f, 1.00f) : new Color(0.76f, 0.80f, 0.82f, 0.96f));

            var box = new StyleBoxTexture
            {
                Texture = _rewardItemTex,
                ContentMarginLeft = 10,
                ContentMarginRight = 10,
                ContentMarginTop = 5,
                ContentMarginBottom = 5,
                ModulateColor = mod
            };
            if (_rewardItemScaled)
            {
                box.TextureMarginLeft = 10;
                box.TextureMarginRight = 10;
                box.TextureMarginTop = 6;
                box.TextureMarginBottom = 6;
            }
            row.AddThemeStyleboxOverride("panel", box);
            return;
        }

        Color sBg = isTop
            ? (isHovered ? new Color(0.45f, 0.34f, 0.14f, 0.98f) : new Color(0.35f, 0.26f, 0.11f, 0.95f))
            : (isHovered ? new Color(0.26f, 0.56f, 0.59f, 0.98f) : new Color(0.19f, 0.43f, 0.46f, 0.95f));
        Color sBorder = isTop
            ? (isHovered ? new Color(1.00f, 0.90f, 0.50f, 1.00f) : SpireGoldAccent)
            : (isHovered ? new Color(0.46f, 0.96f, 0.98f, 1.00f) : new Color(0.28f, 0.84f, 0.88f, 0.88f));
        StyleBoxFlat fallback = CreateCardStyle(style, sBg, sBorder, radius: 7, padX: 9, padY: 5, borderWidth: isTop ? 2 : 1);
        row.AddThemeStyleboxOverride("panel", fallback);
    }

    public static Color GetActionNameColor(HudStyle style, bool isTop) => IsSpire(style)
        ? SpireTextPrimary
        : (isTop ? ClassicTextPrimary : new Color(0.88f, 0.91f, 0.96f, 1.0f));

    public static Color GetActionRankColor(HudStyle style, bool isTop) => IsSpire(style)
        ? (isTop ? new Color(1.00f, 0.96f, 0.78f, 1.0f) : new Color(0.82f, 0.95f, 0.96f, 0.95f))
        : (isTop ? ClassicGoldAccent : ClassicTextMuted);

    public static Color GetActionProbColor(HudStyle style, bool isTop) => IsSpire(style)
        ? (isTop ? new Color(1.00f, 0.96f, 0.76f, 1.0f) : new Color(0.86f, 0.98f, 0.98f, 1.0f))
        : (isTop ? ClassicGoldAccent : ClassicAccentAdvisor);

    public static void ApplyProgressBarStyle(ProgressBar bar, bool isTop, HudStyle style)
    {
        bool spire = IsSpire(style);
        var bg = new StyleBoxFlat
        {
            BgColor = spire ? new Color(0.06f, 0.14f, 0.16f, 0.72f) : new Color(0.04f, 0.06f, 0.10f, 0.85f),
            AntiAliasing = true
        };
        bg.SetCornerRadiusAll(3);

        var fill = new StyleBoxFlat
        {
            BgColor = spire
                ? (isTop ? new Color(1.00f, 0.92f, 0.56f, 0.96f) : new Color(0.45f, 0.95f, 0.97f, 0.92f))
                : (isTop ? new Color(0.96f, 0.76f, 0.24f, 0.95f) : new Color(0.25f, 0.68f, 0.96f, 0.85f)),
            AntiAliasing = true
        };
        fill.SetCornerRadiusAll(3);

        bar.AddThemeStyleboxOverride("background", bg);
        bar.AddThemeStyleboxOverride("fill", fill);
    }

    public static StyleBox CreatePreviewBadgeStyle(HudStyle style)
    {
        if (!IsSpire(style))
        {
            var classic = (StyleBoxFlat)CreateFloatingBadgeStyle(style, isTop: false, probability: 0.25f);
            classic.BgColor = new Color(0.11f, 0.12f, 0.13f, 0.90f);
            classic.BorderColor = ClassicTextMuted;
            return classic;
        }

        EnsureRewardAssetsLoaded();
        if (_rewardSkipTex != null)
        {
            return CreateSkipTextureBox(new Color(0.42f, 0.44f, 0.45f, 0.92f), padX: 11, padY: 3);
        }

        return CreateCardStyle(style, new Color(0.14f, 0.15f, 0.15f, 0.92f), new Color(0.45f, 0.48f, 0.49f, 0.75f),
            radius: 6, padX: 8, padY: 2);
    }

    public static StyleBox CreateFloatingBadgeStyle(HudStyle style, bool isTop, float probability)
    {
        if (!IsSpire(style))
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
            var classic = new StyleBoxFlat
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
            classic.SetBorderWidthAll(1);
            classic.SetCornerRadiusAll(9);
            return classic;
        }

        EnsureRewardAssetsLoaded();
        if (_rewardSkipTex != null)
        {
            if (isTop)
            {
                return CreateSkipTextureBox(new Color(1.28f, 1.00f, 0.46f, 0.98f), padX: 12, padY: 3);
            }
            bool isSecondary = probability >= 0.10f;
            return CreateSkipTextureBox(
                isSecondary ? new Color(0.92f, 0.98f, 0.98f, 0.94f) : new Color(0.56f, 0.60f, 0.62f, 0.84f),
                padX: 11,
                padY: 2);
        }

        if (isTop)
        {
            return CreateCardStyle(style, new Color(0.36f, 0.27f, 0.11f, 0.96f), SpireGoldAccent,
                radius: 6, padX: 9, padY: 3, borderWidth: 2);
        }
        bool secondaryFallback = probability >= 0.10f;
        return CreateCardStyle(
            style,
            secondaryFallback ? SpireClickableBg : SpireClickableOffBg,
            secondaryFallback ? SpireClickableBorder : SpireClickableOffBorder,
            radius: 5,
            padX: 8,
            padY: 2);
    }

    public static Color GetFloatingBadgeTextColor(HudStyle style, bool isTop, float probability, bool preview)
    {
        if (preview)
        {
            return GetTextSecondary(style);
        }
        if (IsSpire(style))
        {
            return isTop
                ? new Color(1.00f, 0.96f, 0.80f, 1.0f)
                : (probability >= 0.10f ? SpireTextPrimary : SpireTextSecondary);
        }
        return isTop
            ? new Color(1.00f, 0.93f, 0.42f, 1.0f)
            : (probability >= 0.10f ? new Color(0.70f, 0.92f, 1.00f, 1.0f) : ClassicTextSecondary);
    }

    private static void ApplySkipTextureButtonTheme(
        Button button,
        Color normalModulate,
        Color hoverModulate,
        Color pressedModulate,
        Color fallbackBg,
        Color fallbackBorder,
        Color fontColor,
        int fontSize,
        int padX,
        int padY)
    {
        EnsureRewardAssetsLoaded();
        if (_rewardSkipTex == null)
        {
            ApplyButtonTheme(button, HudStyle.Spire, fallbackBg, fallbackBorder, fontColor, fontSize, radius: 5, padX: padX, padY: padY);
            return;
        }

        button.FocusMode = Control.FocusModeEnum.None;
        button.MouseDefaultCursorShape = Control.CursorShape.PointingHand;

        button.AddThemeStyleboxOverride("normal", CreateSkipTextureBox(normalModulate, padX, padY));
        button.AddThemeStyleboxOverride("hover", CreateSkipTextureBox(hoverModulate, padX, padY));
        button.AddThemeStyleboxOverride("pressed", CreateSkipTextureBox(pressedModulate, padX, padY));
        button.AddThemeStyleboxOverride("disabled", CreateSkipTextureBox(new Color(0.42f, 0.44f, 0.45f, 0.72f), padX, padY));
        button.AddThemeStyleboxOverride("focus", new StyleBoxEmpty());

        button.AddThemeFontSizeOverride("font_size", fontSize);
        button.AddThemeColorOverride("font_color", fontColor);
        button.AddThemeColorOverride("font_hover_color", SpireTextPrimary);
        button.AddThemeColorOverride("font_pressed_color", SpireTextPrimary);
        button.AddThemeColorOverride("font_disabled_color", SpireTextMuted);
    }

    private static StyleBoxTexture CreateSkipTextureBox(Color modulate, int padX, int padY)
    {
        var box = new StyleBoxTexture
        {
            Texture = _rewardSkipTex,
            ContentMarginLeft = padX,
            ContentMarginRight = padX,
            ContentMarginTop = padY,
            ContentMarginBottom = padY,
            ModulateColor = modulate
        };
        if (_rewardSkipScaled)
        {
            box.TextureMarginLeft = 14;
            box.TextureMarginRight = 14;
            box.TextureMarginTop = 6;
            box.TextureMarginBottom = 6;
        }
        return box;
    }

    private static void EnsureRewardAssetsLoaded()
    {
        if (_rewardAssetsLoaded)
        {
            return;
        }
        _rewardAssetsLoaded = true;
        _rewardPanelTex = TryLoadTexture(RewardPanelTexturePath);
        _rewardBannerTex = TryLoadTexture(RewardBannerTexturePath);

        Texture2D? rawItem = TryLoadTexture(RewardItemButtonPath);
        (_rewardItemTex, _rewardItemScaled) = TryScaleForNineSlice(rawItem, targetWidth: 200, targetHeight: 44);

        Texture2D? rawSkip = TryLoadTexture(RewardSkipButtonPath);
        (_rewardSkipTex, _rewardSkipScaled) = TryScaleForNineSlice(rawSkip, targetWidth: 122, targetHeight: 30);
    }

    private static Texture2D? TryLoadTexture(string path)
    {
        try
        {
            return ResourceLoader.Exists(path) ? ResourceLoader.Load<Texture2D>(path) : null;
        }
        catch
        {
            return null;
        }
    }

    /// <summary>
    /// Downscales high-res 2x game UI textures once to HUD scale so StyleBoxTexture nine-slice margins fit
    /// compact buttons without overlapping; falls back to the raw texture if CPU pixel readback is unavailable.
    /// </summary>
    private static (Texture2D? Texture, bool Scaled) TryScaleForNineSlice(Texture2D? source, int targetWidth, int targetHeight)
    {
        if (source == null)
        {
            return (null, false);
        }
        try
        {
            Image? img = source.GetImage();
            if (img == null)
            {
                return (source, false);
            }
            if (img.IsCompressed())
            {
                img.Decompress();
            }
            img.Resize(targetWidth, targetHeight, Image.Interpolation.Lanczos);
            img.GenerateMipmaps();
            return (ImageTexture.CreateFromImage(img), true);
        }
        catch
        {
            return (source, false);
        }
    }

    private static (Font? Regular, Font? Bold) GetSpireFonts(string language)
    {
        if (FontCache.TryGetValue(language, out (Font? Regular, Font? Bold) cached))
        {
            return cached;
        }

        (string regularPath, string boldPath) = language switch
        {
            "zhs" => ("res://themes/fonts/zhs/source_han_serif_sc_medium_shared.tres",
                      "res://themes/fonts/zhs/source_han_serif_sc_bold_shared.tres"),
            "zht" => ("res://themes/fonts/zht/source_han_serif_tc_medium_shared.tres",
                      "res://themes/fonts/zht/source_han_serif_tc_bold_shared.tres"),
            "jpn" => ("res://themes/fonts/jpn/noto_sans_cjkjp_medium_shared.tres",
                      "res://themes/fonts/jpn/noto_sans_cjkjp_bold_shared.tres"),
            "kor" => ("res://themes/fonts/kor/gyeonggi_cheonnyeon_batang_bold_shared.tres",
                      "res://themes/fonts/kor/gyeonggi_cheonnyeon_batang_bold_shared.tres"),
            "rus" => ("res://themes/fonts/rus/fira_sans_extra_condensed_regular_shared.tres",
                      "res://themes/fonts/rus/fira_sans_extra_condensed_bold_shared.tres"),
            _ => (KreonRegularPath, KreonBoldPath)
        };

        Font? kreonRegular = TryLoadFont(KreonRegularPath);
        Font? kreonBold = TryLoadFont(KreonBoldPath);

        Font? regular = WrapWithFallbacks(TryLoadFont(regularPath) ?? kreonRegular, kreonRegular);
        Font? bold = WrapWithFallbacks(TryLoadFont(boldPath) ?? kreonBold ?? regular, kreonBold ?? kreonRegular);

        var pair = (regular, bold);
        FontCache[language] = pair;
        return pair;
    }

    private static Font? TryLoadFont(string path)
    {
        try
        {
            return ResourceLoader.Exists(path) ? ResourceLoader.Load<Font>(path) : null;
        }
        catch
        {
            return null;
        }
    }

    /// <summary>Wraps a shared game font in a private FontVariation so fallbacks for symbols (★, Δ, ·) never mutate game resources.</summary>
    private static Font? WrapWithFallbacks(Font? primary, Font? latinFallback)
    {
        if (primary == null)
        {
            return null;
        }

        var fallbacks = new Godot.Collections.Array<Font>();
        if (latinFallback != null && !ReferenceEquals(latinFallback, primary))
        {
            fallbacks.Add(latinFallback);
        }
        try
        {
            Font? engineFallback = ThemeDB.FallbackFont;
            if (engineFallback != null
                && !ReferenceEquals(engineFallback, primary)
                && !ReferenceEquals(engineFallback, latinFallback))
            {
                fallbacks.Add(engineFallback);
            }
        }
        catch
        {
            // FallbackFont unavailable outside an active Godot scene tree.
        }

        if (fallbacks.Count == 0)
        {
            return primary;
        }

        return new FontVariation
        {
            BaseFont = primary,
            Fallbacks = fallbacks
        };
    }
}
