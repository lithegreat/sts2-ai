using System.Collections.Generic;
using System.Runtime.CompilerServices;
using System.Text.Json;

namespace Sts2Rl.Inference;

public enum AiModMode
{
    Off = 0,
    Advisor = 1,
    AutoCombat = 2,
    AutoFullRun = 3,
}

/// <summary>
/// Typed HUD copy backed by one JSON table per game language (<c>i18n/&lt;code&gt;.json</c>, keys match member names).
/// Missing entries fall back to English, so adding a language only takes a new JSON file.
/// </summary>
public sealed class HudStrings
{
    public const string FallbackLanguage = "eng";

    private readonly Dictionary<string, string> _table;
    private readonly HudStrings? _fallback;

    public HudStrings(string? json, HudStrings? fallback = null)
    {
        _table = Parse(json);
        _fallback = fallback;
    }

    /// <summary>Maps the game's language code (or an OS locale such as <c>zh_TW</c>) to a table file name.</summary>
    public static string NormalizeLanguageCode(string? code)
    {
        if (string.IsNullOrWhiteSpace(code))
        {
            return FallbackLanguage;
        }

        string norm = code.Trim().ToLowerInvariant().Replace('_', '-');
        if (norm.StartsWith("zh"))
        {
            return norm == "zht" || norm.Contains("hant") || norm.Contains("tw") || norm.Contains("hk") || norm.Contains("mo")
                ? "zht"
                : "zhs";
        }
        return norm == "en" || norm.StartsWith("en-") ? FallbackLanguage
            : norm == "spa" ? "esp" // Latin American and European Spanish share one table.
            : norm;
    }

    // Header & chrome.
    public string Title => Text();
    public string HeaderDragTooltip => Text();
    public string StyleButton(HudStyle style) => Text($"StyleButton.{style}");
    public string StyleTooltip => Text();
    public string OpacityTooltip => Text();
    public string CollapseTooltip => Text();
    public string CompactButton(bool compact) => Text(compact ? "CompactButtonOn" : "CompactButtonOff");
    public string CompactTooltip => Text();
    public string ResizeTooltip => Text();

    // Modes.
    public string ModeBadgeTooltip => Text();
    public string ModeShort(AiModMode mode) => Text($"ModeShort.{mode}");
    public string ModeDisplay(AiModMode mode) => Text($"ModeDisplay.{mode}");
    public string ModeTooltip(AiModMode mode) => Text($"ModeTooltip.{mode}");

    // Toolbar.
    public string StepButton => Text();
    public string StepTooltip => Text();
    public string SpeedTooltip => Text();
    public string WinBadgesButton(bool enabled) => Text(enabled ? "WinBadgesButtonOn" : "WinBadgesButtonOff");
    public string WinBadgesTooltip => Text();
    public string ProbBadgesButton(bool enabled) => Text(enabled ? "ProbBadgesButtonOn" : "ProbBadgesButtonOff");
    public string ProbBadgesTooltip => Text();
    public string DeltaThresholdTooltip => Text();
    public string ForecastTooltip => Text();
    public string ForecastBaseline => Text();
    public string FormatForecastBest(string change) => Format(nameof(FormatForecastBest), change);
    public string FormatForecastExpected(string change) => Format(nameof(FormatForecastExpected), change);
    public string FormatForecastDiscard(string change) => Format(nameof(FormatForecastDiscard), change);

    // KPI & section titles.
    public string KpiWin => Text();
    public string KpiValue => Text();
    public string KpiEstHp => Text();
    public string KpiRemFloors => Text();
    public string KpiFloor => Text();

    public string CompactWin(float winPct) => Format(nameof(CompactWin), winPct * 100f);
    public string FormatFloorShort(int floor) => Format(nameof(FormatFloorShort), floor);
    public string FormatRemFloors(float rem) => Format(nameof(FormatRemFloors), rem);
    public string FormatCoop(int players) => Format(nameof(FormatCoop), players);

    public string RecHeading => Text();
    public string RecHint => Text();
    public string RecRowTooltip(string label, float pct) => Format(nameof(RecRowTooltip), label, pct);
    public string FooterHint => Text();

    // Status & banners.
    public string StatusPaused => Text();
    public string StatusWaiting => Text();
    public string StatusUnsupportedCharacter => Text();
    public string StatusTransition => Text();
    public string StatusTeammateActing => Text();
    public string StatusTeammateThinking(float remainSec) => Format(nameof(StatusTeammateThinking), remainSec);
    public string StatusAutoPaused(int count, string err) => Format(nameof(StatusAutoPaused), count, err);
    public string StatusWaitingTeammate(string allyName, string actionLabel, float remainSec) =>
        Format(nameof(StatusWaitingTeammate), allyName, actionLabel, remainSec);
    public string WarnUnknownCards(string cardNames) => Format(nameof(WarnUnknownCards), cardNames);
    public string WarnNonStandardMode => Text();

    /// <summary>Fixed words of the action list and decision kinds (<c>Label.*</c> entries).</summary>
    public string ActionLabel(string key) => Text("Label." + key);

    private string Text([CallerMemberName] string key = "") =>
        _table.GetValueOrDefault(key) ?? _fallback?.Text(key) ?? key;

    private string Format(string key, params object[] args) => string.Format(Text(key), args);

    private static Dictionary<string, string> Parse(string? json)
    {
        try
        {
            return JsonSerializer.Deserialize<Dictionary<string, string>>(json ?? "{}") ?? new();
        }
        catch (JsonException)
        {
            return new();
        }
    }
}
