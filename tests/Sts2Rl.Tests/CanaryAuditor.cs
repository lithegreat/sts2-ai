using System.Reflection;
using System.Text.Json;
using System.Text.RegularExpressions;

namespace Sts2Rl.Tests;

public sealed record CanaryFinding(string Path, string Name, string Token);

public sealed record CanaryReport(
    IReadOnlyList<CanaryFinding> Findings,
    IReadOnlyList<string> Exemptions,
    IReadOnlyList<(string Path, string Name)> CheckedNames);

public static class CanaryAuditor
{
    private const string ObservationNamespace = "Sts2Rl.Contracts.Observation";

    public static CanaryReport AuditContracts(Assembly assembly, string allowlistPath)
    {
        var policy = LoadPolicy(allowlistPath);
        var names = CollectObservationNames(assembly);
        return Audit(names, policy.BlockedTokens, policy.AllowedPaths);
    }

    public static CanaryReport AuditNames(IEnumerable<(string Path, string Name)> names, string allowlistPath)
    {
        var policy = LoadPolicy(allowlistPath);
        return Audit(names, policy.BlockedTokens, policy.AllowedPaths);
    }

    private static CanaryReport Audit(
        IEnumerable<(string Path, string Name)> source,
        IReadOnlySet<string> blockedTokens,
        IReadOnlySet<string> allowedPaths)
    {
        var checkedNames = new List<(string Path, string Name)>();
        var findings = new List<CanaryFinding>();
        var exemptions = new List<string>();

        foreach (var (path, name) in source.OrderBy(x => x.Path, StringComparer.Ordinal))
        {
            checkedNames.Add((path, name));
            foreach (var token in FindBlockedTokens(name, blockedTokens))
            {
                if (allowedPaths.Contains(path))
                {
                    exemptions.Add($"{path}:{token}");
                }
                else
                {
                    findings.Add(new CanaryFinding(path, name, token));
                }
            }
        }

        return new CanaryReport(findings, exemptions, checkedNames);
    }

    public static IReadOnlyList<string> FindBlockedTokens(string identifier, IReadOnlySet<string> blockedTokens)
    {
        var tokens = Tokenize(identifier);
        var normalized = string.Join("_", tokens);
        var hits = new List<string>();

        foreach (var blocked in blockedTokens.OrderBy(b => b, StringComparer.Ordinal))
        {
            if (blocked.Contains('_'))
            {
                if (normalized.Contains(blocked, StringComparison.Ordinal))
                {
                    hits.Add(blocked);
                }
            }
            else if (tokens.Contains(blocked, StringComparer.Ordinal))
            {
                hits.Add(blocked);
            }
        }

        return hits;
    }

    public static IReadOnlyList<string> Tokenize(string identifier)
    {
        var first = Regex.Replace(identifier, "([A-Z]+)([A-Z][a-z])", "$1_$2");
        var second = Regex.Replace(first, "([a-z0-9])([A-Z])", "$1_$2");
        return Regex.Split(second.ToLowerInvariant(), "[^a-z0-9]+")
            .Where(t => t.Length > 0)
            .ToArray();
    }

    private static List<(string Path, string Name)> CollectObservationNames(Assembly assembly)
    {
        var names = new List<(string Path, string Name)>();
        var types = assembly.GetExportedTypes()
            .Where(t => string.Equals(t.Namespace, ObservationNamespace, StringComparison.Ordinal))
            .OrderBy(t => t.FullName, StringComparer.Ordinal);

        foreach (var type in types)
        {
            names.Add(($"type:{type.FullName}", type.Name));
            if (type.IsEnum)
            {
                foreach (var enumName in Enum.GetNames(type).OrderBy(n => n, StringComparer.Ordinal))
                {
                    names.Add(($"enum:{type.FullName}.{enumName}", enumName));
                }
            }

            foreach (var property in type.GetProperties(BindingFlags.Public | BindingFlags.Instance |
                                                         BindingFlags.Static | BindingFlags.DeclaredOnly))
            {
                names.Add(($"property:{type.FullName}.{property.Name}", property.Name));
            }

            foreach (var field in type.GetFields(BindingFlags.Public | BindingFlags.Instance |
                                                 BindingFlags.Static | BindingFlags.DeclaredOnly))
            {
                names.Add(($"field:{type.FullName}.{field.Name}", field.Name));
            }
        }

        return names;
    }

    private static (IReadOnlySet<string> BlockedTokens, IReadOnlySet<string> AllowedPaths) LoadPolicy(string path)
    {
        using var document = JsonDocument.Parse(File.ReadAllText(path));
        var root = document.RootElement;

        var blocked = new HashSet<string>(StringComparer.Ordinal);
        foreach (var entry in root.GetProperty("blocked_tokens").EnumerateArray())
        {
            var token = entry.GetString();
            if (string.IsNullOrWhiteSpace(token))
            {
                throw new InvalidOperationException("Canary policy contains an empty blocked token.");
            }

            blocked.Add(token.ToLowerInvariant());
        }

        var allowed = new HashSet<string>(StringComparer.Ordinal);
        foreach (var entry in root.GetProperty("allowed").EnumerateArray())
        {
            var allowedPath = entry.GetProperty("path").GetString();
            var reason = entry.GetProperty("reason").GetString();
            if (string.IsNullOrWhiteSpace(allowedPath) || string.IsNullOrWhiteSpace(reason))
            {
                throw new InvalidOperationException("Every canary allowlist entry needs a path and a reason.");
            }

            allowed.Add(allowedPath);
        }

        return (blocked, allowed);
    }
}
