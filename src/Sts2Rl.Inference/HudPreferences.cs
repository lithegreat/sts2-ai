using System;
using System.Text.Json;

namespace Sts2Rl.Inference;

public enum HudStyle
{
    /// <summary>Slay the Spire 2 native slate-stone, bevel and antique-gold style.</summary>
    Spire = 0,
    /// <summary>Original dark glassmorphic HUD style.</summary>
    Classic = 1
}

public sealed class HudPreferences
{
    public static readonly float[] DelayPresets = { 0.10f, 0.25f, 0.45f, 0.80f, 1.50f, 2.50f };
    public const int DefaultDelayPresetIndex = 2; // 0.45s

    /// <summary>Smallest win rate change worth showing, in percentage points.</summary>
    public static readonly float[] DeltaThresholdPresets = { 0.1f, 0.3f, 0.5f, 1f, 2f, 5f };
    public const int DefaultDeltaThresholdIndex = 1; // 0.3

    public const int DefaultRecommendationCount = 5;
    public const int MaxRecommendationCount = 10;

    public bool HasCustomPosition { get; set; }
    public float PosX { get; set; }
    public float PosY { get; set; }
    public bool Collapsed { get; set; }
    public bool Compact { get; set; }
    /// <summary>HUD visual theme; null in settings saved before dual styles existed (migrates to Classic).</summary>
    public HudStyle? Style { get; set; }
    public int OpacityLevel { get; set; }
    /// <summary>Tags with the recommendation probability.</summary>
    public bool ShowFloatingBadges { get; set; } = true;
    /// <summary>Tags with the win rate change; null in settings saved when one switch covered both.</summary>
    public bool? ShowWinRateBadges { get; set; }
    public int DelayPresetIndex { get; set; } = DefaultDelayPresetIndex;
    public int DeltaThresholdIndex { get; set; } = DefaultDeltaThresholdIndex;
    /// <summary>Most rows the expanded recommendation list shows.</summary>
    public int RecommendationCount { get; set; } = DefaultRecommendationCount;

    public static int NormalizeRecommendationCount(int count) => Math.Clamp(count, 1, MaxRecommendationCount);

    /// <summary>
    /// Row limit after dragging an edge by <paramref name="steps"/> rows (positive grows). Fewer actions than
    /// the saved limit may be on screen, so growing never lowers it.
    /// </summary>
    public static int ResizeRecommendationCount(int saved, int shown, int steps)
    {
        if (steps == 0)
        {
            return saved;
        }
        int target = shown + steps;
        return NormalizeRecommendationCount(steps > 0 ? Math.Max(saved, target) : target);
    }

    public static HudStyle NormalizeStyle(HudStyle style) =>
        style == HudStyle.Classic ? HudStyle.Classic : HudStyle.Spire;

    public static float GetOpacityAlpha(int level) => NormalizeOpacityLevel(level) switch
    {
        1 => 0.86f,
        2 => 0.68f,
        3 => 0.50f,
        _ => 1.00f
    };

    public static string GetOpacityLabel(int level) => NormalizeOpacityLevel(level) switch
    {
        1 => "85%",
        2 => "70%",
        3 => "50%",
        _ => "100%"
    };

    public static int NormalizeOpacityLevel(int level)
    {
        int normalized = level % 4;
        return normalized < 0 ? normalized + 4 : normalized;
    }

    public static int NormalizeDelayPresetIndex(int index)
    {
        int count = DelayPresets.Length;
        int normalized = index % count;
        return normalized < 0 ? normalized + count : normalized;
    }

    public static float GetDelaySeconds(int index) => DelayPresets[NormalizeDelayPresetIndex(index)];

    public static int NormalizeDeltaThresholdIndex(int index)
    {
        int count = DeltaThresholdPresets.Length;
        int normalized = index % count;
        return normalized < 0 ? normalized + count : normalized;
    }

    public static float GetDeltaThreshold(int index) => DeltaThresholdPresets[NormalizeDeltaThresholdIndex(index)];

    public HudPreferences Sanitize(HudStyle missingStyleDefault = HudStyle.Spire)
    {
        bool validPos = HasCustomPosition
            && float.IsFinite(PosX)
            && float.IsFinite(PosY);
        return new HudPreferences
        {
            HasCustomPosition = validPos,
            PosX = validPos ? PosX : 0f,
            PosY = validPos ? PosY : 0f,
            Collapsed = Collapsed,
            Compact = Compact,
            Style = Style.HasValue ? NormalizeStyle(Style.Value) : NormalizeStyle(missingStyleDefault),
            OpacityLevel = NormalizeOpacityLevel(OpacityLevel),
            ShowFloatingBadges = ShowFloatingBadges,
            ShowWinRateBadges = ShowWinRateBadges ?? ShowFloatingBadges,
            DelayPresetIndex = NormalizeDelayPresetIndex(DelayPresetIndex),
            DeltaThresholdIndex = NormalizeDeltaThresholdIndex(DeltaThresholdIndex),
            RecommendationCount = NormalizeRecommendationCount(RecommendationCount)
        };
    }
}

public static class HudGeometry
{
    public static (float X, float Y) ComputeDefaultPosition(
        float viewportWidth,
        float viewportHeight,
        float panelWidth,
        float panelHeight,
        float margin = 16f)
    {
        float rawX = viewportWidth - panelWidth - margin;
        float rawY = margin;
        return ClampPosition(rawX, rawY, viewportWidth, viewportHeight, panelWidth, panelHeight, margin);
    }

    public static (float X, float Y) ClampPosition(
        float x,
        float y,
        float viewportWidth,
        float viewportHeight,
        float panelWidth,
        float panelHeight,
        float margin = 8f)
    {
        if (!float.IsFinite(x)) x = margin;
        if (!float.IsFinite(y)) y = margin;

        float safeMargin = MathF.Max(0f, margin);
        float maxX = MathF.Max(safeMargin, viewportWidth - panelWidth - safeMargin);
        float maxY = MathF.Max(safeMargin, viewportHeight - panelHeight - safeMargin);

        float clampedX = Math.Clamp(x, safeMargin, maxX);
        float clampedY = Math.Clamp(y, safeMargin, maxY);
        return (clampedX, clampedY);
    }

    public static (float X, float Y) ClampBadgePosition(
        float anchorX,
        float anchorY,
        float badgeWidth,
        float badgeHeight,
        float viewportWidth,
        float viewportHeight,
        float margin = 4f)
    {
        return ClampBadgePosition(
            anchorX,
            anchorY,
            anchorWidth: 0f,
            anchorHeight: 0f,
            badgeWidth,
            badgeHeight,
            viewportWidth,
            viewportHeight,
            BadgePlacement.AboveLeft,
            margin);
    }

    public static (float X, float Y) ClampBadgePosition(
        float anchorX,
        float anchorY,
        float anchorWidth,
        float anchorHeight,
        float badgeWidth,
        float badgeHeight,
        float viewportWidth,
        float viewportHeight,
        BadgePlacement placement = BadgePlacement.AboveLeft,
        float margin = 4f)
    {
        float desiredX;
        float desiredY;
        switch (placement)
        {
            case BadgePlacement.LeftCenter:
                desiredX = anchorX - badgeWidth - 6f;
                desiredY = anchorY + MathF.Max(0f, (anchorHeight - badgeHeight) * 0.5f);
                if (desiredX < margin)
                {
                    // No room to the left of the button: fall back inside the right edge, vertically centered.
                    desiredX = anchorX + MathF.Max(4f, anchorWidth - badgeWidth - 8f);
                }
                break;
            case BadgePlacement.Below:
                desiredX = anchorX + (anchorWidth - badgeWidth) * 0.5f;
                desiredY = anchorY + anchorHeight + 2f;
                break;
            default:
                desiredX = anchorX + 4f;
                desiredY = anchorY - badgeHeight - 4f;
                if (desiredY < margin)
                {
                    desiredY = anchorY + 4f;
                }
                break;
        }
        return ClampPosition(desiredX, desiredY, viewportWidth, viewportHeight, badgeWidth, badgeHeight, margin);
    }
}

public enum BadgePlacement
{
    AboveLeft = 0,
    LeftCenter = 1,
    Below = 2
}

/// <summary>
/// Pure JSON codec for HUD preferences (storage I/O is delegated to ModStorage by the PlayerMod).
/// </summary>
public static class HudPreferencesCodec
{
    private static readonly JsonSerializerOptions JsonOptions = new()
    {
        WriteIndented = true
    };

    public static HudPreferences Deserialize(string? json)
    {
        if (string.IsNullOrWhiteSpace(json))
        {
            // Fresh install (no saved settings yet): default to the game-art Spire style.
            return new HudPreferences().Sanitize(HudStyle.Spire);
        }
        try
        {
            HudPreferences? parsed = JsonSerializer.Deserialize<HudPreferences>(json, JsonOptions);
            // Existing settings saved before Style existed keep the familiar Classic UI.
            return parsed?.Sanitize(HudStyle.Classic) ?? new HudPreferences().Sanitize(HudStyle.Spire);
        }
        catch
        {
            return new HudPreferences().Sanitize(HudStyle.Spire);
        }
    }

    public static string Serialize(HudPreferences preferences)
    {
        ArgumentNullException.ThrowIfNull(preferences);
        return JsonSerializer.Serialize(preferences.Sanitize(), JsonOptions);
    }
}
