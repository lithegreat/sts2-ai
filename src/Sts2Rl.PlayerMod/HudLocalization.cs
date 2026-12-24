using System;
using System.Collections.Generic;
using Godot;
using MegaCrit.Sts2.Core.Localization;
using MegaCrit.Sts2.Core.Modding;
using Sts2Rl.Inference;

namespace Sts2AiAutoPlay;

/// <summary>
/// Follows the game's active language and loads the matching HUD table through ModStorage.
/// </summary>
internal static class HudLocalization
{
    private static readonly Dictionary<string, HudStrings> Cache = new(StringComparer.Ordinal);

    public static HudStrings Current => For(DetectGameLanguage());

    public static string DetectGameLanguage()
    {
        string? lang = null;
        try
        {
            lang = LocManager.Instance?.Language;
        }
        catch
        {
            // LocManager may not be initialized yet.
        }

        if (string.IsNullOrWhiteSpace(lang))
        {
            try
            {
                lang = TranslationServer.GetLocale();
            }
            catch
            {
                lang = null;
            }
        }

        return HudStrings.NormalizeLanguageCode(lang);
    }

    public static HudStrings For(string language)
    {
        if (Cache.TryGetValue(language, out HudStrings? cached))
        {
            return cached;
        }

        HudStrings? fallback = language == HudStrings.FallbackLanguage ? null : For(HudStrings.FallbackLanguage);
        ModStorage storage = ModStorage.For(PlayerAiMod.ModId);
        string path = $"data/i18n/{language}.json";
        string? json = storage.ModFolderFileExists(path) ? storage.ReadModFolderText(path) : null;
        return Cache[language] = new HudStrings(json, fallback);
    }
}
