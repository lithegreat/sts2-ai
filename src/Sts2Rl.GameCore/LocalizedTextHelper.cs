using System;
using System.Text.RegularExpressions;
using MegaCrit.Sts2.Core.Entities.RestSite;
using MegaCrit.Sts2.Core.Events;
using MegaCrit.Sts2.Core.Localization;
using MegaCrit.Sts2.Core.Models;

namespace Sts2Rl.GameCore;

/// <summary>
/// Safe localized UI label formatting for HUD display with automatic BBCode stripping
/// and fallback to canonical ModelId entries. Never used in ObservationSnapshot encoding.
/// </summary>
public static partial class LocalizedTextHelper
{
    [GeneratedRegex(@"\[/?[^\]]+\]", RegexOptions.Compiled)]
    private static partial Regex BbCodeRegex();

    [GeneratedRegex(@"\s+", RegexOptions.Compiled)]
    private static partial Regex WhitespaceRegex();

    public static string CleanText(string? raw, string fallback)
    {
        if (string.IsNullOrWhiteSpace(raw))
        {
            return fallback;
        }
        string stripped = BbCodeRegex().Replace(raw, string.Empty);
        stripped = WhitespaceRegex().Replace(stripped, " ").Trim();
        return string.IsNullOrEmpty(stripped) ? fallback : stripped;
    }

    public static string FormatLocString(LocString? loc, string fallback)
    {
        if (loc == null)
        {
            return fallback;
        }
        try
        {
            if (loc.Exists())
            {
                return CleanText(loc.GetFormattedText(), fallback);
            }
        }
        catch
        {
            try
            {
                return CleanText(loc.GetRawText(), fallback);
            }
            catch
            {
                // Fall back to canonical entry name.
            }
        }
        return fallback;
    }

    public static string FormatCard(CardModel? card, string fallback = "Card")
    {
        if (card == null)
        {
            return fallback;
        }
        string idFallback = card.CurrentUpgradeLevel > 0
            ? $"{card.Id.Entry}+{card.CurrentUpgradeLevel}"
            : card.Id.Entry;
        try
        {
            return CleanText(card.Title, idFallback);
        }
        catch
        {
            return idFallback;
        }
    }

    public static string FormatRelic(RelicModel? relic, string fallback = "Relic")
    {
        if (relic == null)
        {
            return fallback;
        }
        return FormatLocString(relic.Title, relic.Id.Entry);
    }

    public static string FormatPotion(PotionModel? potion, string fallback = "Potion")
    {
        if (potion == null)
        {
            return fallback;
        }
        return FormatLocString(potion.Title, potion.Id.Entry);
    }

    public static string FormatMonster(MonsterModel? monster, string fallback = "Enemy")
    {
        if (monster == null)
        {
            return fallback;
        }
        return FormatLocString(monster.Title, monster.Id.Entry);
    }

    public static string FormatCharacter(CharacterModel? character, string fallback = "Ally")
    {
        if (character == null)
        {
            return fallback;
        }
        return FormatLocString(character.Title, character.Id.Entry);
    }

    public static string FormatEventOption(EventOption? option, string fallback)
    {
        if (option == null)
        {
            return fallback;
        }
        return FormatLocString(option.Title, fallback);
    }

    public static string FormatRestOption(RestSiteOption? option, string fallback)
    {
        if (option == null)
        {
            return fallback;
        }
        return FormatLocString(option.Title, fallback);
    }
}
