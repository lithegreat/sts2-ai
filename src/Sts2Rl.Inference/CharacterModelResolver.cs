using System;
using System.Collections.Generic;
using System.IO;

namespace Sts2Rl.Inference;

/// <summary>
/// Resolves per-character .s2m model weights with automatic fallback to model.s2m.
/// </summary>
public static class CharacterModelResolver
{
    public static (string? ModelPath, string DisplayName) Resolve(string modDir, string? characterKey)
    {
        if (string.IsNullOrWhiteSpace(modDir))
            return (null, string.Empty);

        string modelsDir = Path.Combine(modDir, "models");
        if (!string.IsNullOrWhiteSpace(characterKey))
        {
            foreach (string variant in EnumerateKeyVariants(characterKey))
            {
                string[] candidates =
                {
                    Path.Combine(modelsDir, $"{variant}.s2m"),
                    Path.Combine(modelsDir, $"model_{variant}.s2m"),
                    Path.Combine(modDir, $"model_{variant}.s2m"),
                };
                foreach (string candidate in candidates)
                {
                    if (File.Exists(candidate)) return (candidate, Path.GetFileName(candidate));
                }
            }
        }

        string[] fallbacks =
        {
            Path.Combine(modDir, "model.s2m"),
            Path.Combine(modelsDir, "default.s2m"),
            Path.Combine(modelsDir, "model.s2m"),
        };
        foreach (string fb in fallbacks)
        {
            if (File.Exists(fb)) return (fb, Path.GetFileName(fb));
        }
        return (null, string.Empty);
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
