using System;
using System.Collections.Generic;

namespace Sts2Rl.Inference;

/// <summary>
/// Resolves per-character and multiplayer co-op SpireNet (.snm) model weights using relative
/// ModStorage keys (no direct filesystem access).
/// </summary>
public static class CharacterModelResolver
{
    public static (string? RelativePath, string DisplayName) ResolveSnm(
        Func<string, bool> fileExists,
        string? characterKey)
        => ResolveByExtension(fileExists, characterKey, ".snm", "spirenet");

    public static (string? RelativePath, string DisplayName) ResolveCoopSnm(
        Func<string, bool> fileExists,
        string? characterKey,
        int playerCount = 0)
    {
        ArgumentNullException.ThrowIfNull(fileExists);
        // 1. Prefer party-size-specific co-op model when available (e.g., models/COOP_2P.snm for 2-player co-op).
        if (playerCount is 2 or 3)
        {
            string tag = $"{playerCount}P";
            if (!string.IsNullOrWhiteSpace(characterKey))
            {
                foreach (string variant in EnumerateKeyVariants(characterKey))
                {
                    string[] perCharSized =
                    {
                        $"models/COOP_{tag}_{variant}.snm",
                        $"models/{variant}_COOP_{tag}.snm",
                    };
                    foreach (string candidate in perCharSized)
                    {
                        if (fileExists(candidate))
                        {
                            return (candidate, ExtractDisplayName(candidate));
                        }
                    }
                }
            }

            string[] sizedCoop =
            {
                $"models/COOP_{tag}.snm",
                $"coop_{playerCount}p.snm",
            };
            foreach (string candidate in sizedCoop)
            {
                if (fileExists(candidate))
                {
                    return (candidate, ExtractDisplayName(candidate));
                }
            }
        }

        // 2. Prefer universal multiplayer co-op fine-tuned model (per-character COOP_<CHAR>.snm or universal COOP.snm).
        if (!string.IsNullOrWhiteSpace(characterKey))
        {
            foreach (string variant in EnumerateKeyVariants(characterKey))
            {
                string[] perCharCoop =
                {
                    $"models/COOP_{variant}.snm",
                    $"models/{variant}_COOP.snm",
                };
                foreach (string candidate in perCharCoop)
                {
                    if (fileExists(candidate))
                    {
                        return (candidate, ExtractDisplayName(candidate));
                    }
                }
            }
        }

        string[] universalCoop =
        {
            "models/COOP.snm",
            "coop.snm",
        };
        foreach (string candidate in universalCoop)
        {
            if (fileExists(candidate))
            {
                return (candidate, ExtractDisplayName(candidate));
            }
        }

        // 3. Fall back cleanly to standard per-character .snm model.
        return ResolveSnm(fileExists, characterKey);
    }

    /// <summary>
    /// Whether a model was built for this character. Gate co-op routing on this: the universal COOP
    /// weights would otherwise silently accept characters added by other mods.
    /// </summary>
    public static bool HasCharacterModel(Func<string, bool> fileExists, string characterKey)
    {
        if (ResolveSnm(fileExists, characterKey).RelativePath != null)
        {
            return true;
        }
        foreach (string variant in EnumerateKeyVariants(characterKey))
        {
            if (fileExists($"models/COOP_{variant}.snm") || fileExists($"models/{variant}_COOP.snm"))
            {
                return true;
            }
        }
        return false;
    }

    private static (string? RelativePath, string DisplayName) ResolveByExtension(
        Func<string, bool> fileExists,
        string? characterKey,
        string ext,
        string defaultBaseName)
    {
        ArgumentNullException.ThrowIfNull(fileExists);

        if (!string.IsNullOrWhiteSpace(characterKey))
        {
            foreach (string variant in EnumerateKeyVariants(characterKey))
            {
                string[] candidates =
                {
                    $"models/{variant}{ext}",
                    $"models/{defaultBaseName}_{variant}{ext}",
                    $"{defaultBaseName}_{variant}{ext}",
                };
                foreach (string candidate in candidates)
                {
                    if (fileExists(candidate))
                    {
                        return (candidate, ExtractDisplayName(candidate));
                    }
                }
            }
        }

        string[] fallbacks =
        {
            $"{defaultBaseName}{ext}",
            $"models/default{ext}",
            $"models/{defaultBaseName}{ext}",
        };
        foreach (string fb in fallbacks)
        {
            if (fileExists(fb))
            {
                return (fb, ExtractDisplayName(fb));
            }
        }
        return (null, string.Empty);
    }

    private static string ExtractDisplayName(string relativePath)
    {
        int slash = relativePath.LastIndexOf('/');
        return slash >= 0 && slash + 1 < relativePath.Length
            ? relativePath[(slash + 1)..]
            : relativePath;
    }

    private static IEnumerable<string> EnumerateKeyVariants(string rawKey)
    {
        string key = rawKey.Trim();
        int dot = key.LastIndexOf('.');
        if (dot >= 0 && dot + 1 < key.Length) key = key[(dot + 1)..];

        string upper = key.ToUpperInvariant();
        string lower = key.ToLowerInvariant();
        yield return upper;
        if (!string.Equals(lower, upper, StringComparison.Ordinal)) yield return lower;

        if (upper.StartsWith("THE_", StringComparison.Ordinal) && upper.Length > 4)
        {
            string trimmed = upper[4..];
            yield return trimmed;
            yield return trimmed.ToLowerInvariant();
        }
        else if (upper.Length > 0)
        {
            string prefixed = "THE_" + upper;
            yield return prefixed;
            yield return prefixed.ToLowerInvariant();
        }
    }
}
