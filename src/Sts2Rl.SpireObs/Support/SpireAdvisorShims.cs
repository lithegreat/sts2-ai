using System;
using Godot;

namespace SpireAdvisor
{
    internal static class Log
    {
        public static void Info(string msg) => GD.Print($"[Sts2AiAutoPlay/SpireObs] {msg}");
        public static void Warn(string msg) => GD.Print($"[Sts2AiAutoPlay/SpireObs][WARN] {msg}");
        public static void Error(string msg) => GD.PrintErr($"[Sts2AiAutoPlay/SpireObs][ERR] {msg}");
    }

    internal static class Config
    {
        public static string NormalizeLanguage(string? setting)
        {
            if (string.IsNullOrWhiteSpace(setting)) return "auto";
            string s = setting.Trim().ToLowerInvariant();
            if (s.StartsWith("zh", StringComparison.Ordinal)) return "zh";
            if (s.StartsWith("en", StringComparison.Ordinal)) return "en";
            return "auto";
        }
    }
}

namespace SpireAdvisor.Game
{
    /// <summary>
    /// Minimal stub for rf=795 mode (KnownDrawPositions bit 11 is not used by rf=795 models).
    /// </summary>
    public static class DrawKnowledgeTracker
    {
        public static bool IsFullyInstalled => false;
        public static void ResetTransientState() { }
    }
}

namespace SpireHost.Engine
{
    /// <summary>
    /// Zero-overhead no-op profiler stub (replaces native clock_gettime / Process / File profiler).
    /// </summary>
    internal static class HostProfile
    {
        public static bool On => false;
        public static string[]? EncNames;
        public static void EncLapStart() { }
        public static void EncLap(int section) { }
    }
}

namespace SpireHost.Boot
{
    internal static class GameAssemblies
    {
        public const string PinnedVersion = "v0.114.0";
    }
}
