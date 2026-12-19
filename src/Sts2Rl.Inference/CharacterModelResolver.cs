using System;
using System.Collections.Generic;

namespace Sts2Rl.Inference;

/// <summary>
/// Resolves per-character .s2m model weights using relative ModStorage keys,
/// with automatic fallback to model.s2m (no direct filesystem access).
/// </summary>
public static class CharacterModelResolver
{
    public static (string? RelativePath, string DisplayName) Resolve(
        Func<string, bool> fileExists,
        string? characterKey)
    {
        ArgumentNullException.ThrowIfNull(fileExists);

        if (!string.IsNullOrWhiteSpace(characterKey))
        {
            foreach (string variant in EnumerateKeyVariants(characterKey))
            {
                string[] candidates =
                {
                    $"models/{variant}.s2m",
                    $"models/model_{variant}.s2m",
                    $"model_{variant}.s2m",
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
            "model.s2m",
            "models/default.s2m",
            "models/model.s2m",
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
