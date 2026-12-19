using System;
using System.IO;
using System.Runtime.CompilerServices;
using SpireHost.Boot;

namespace Sts2Rl.HeadlessHost;

/// <summary>
/// Thin no-inlining entry point for the pure-.NET Godot-free STS2 RL headless host.
/// Installs SpireHost's assembly resolver for sts2.dll before touching any game type.
/// </summary>
public static class Program
{
    public static int Main(string[] args)
    {
        string? gameDir = GetArg(args, "--game-dir")
            ?? Environment.GetEnvironmentVariable("SPIREHOST_GAME_DIR")
            ?? FindDefaultGameDir();

        try
        {
            GameAssemblies.Install(gameDir);
        }
        catch (Exception ex)
        {
            Console.Error.WriteLine($"[Sts2Rl.HeadlessHost] GameAssemblies.Install failed: {ex.Message}");
            return 3;
        }

        return RunAfterResolverInstalled(args);
    }

    [MethodImpl(MethodImplOptions.NoInlining)]
    private static int RunAfterResolverInstalled(string[] args)
    {
        string vocabPath = GetArg(args, "--vocab")
            ?? Environment.GetEnvironmentVariable("STS2RL_VOCAB_PATH")
            ?? Path.Combine(AppContext.BaseDirectory, "data", "vocab_v1.json");

        string? benchArg = GetArg(args, "--bench");
        if (!string.IsNullOrEmpty(benchArg))
        {
            int episodes = int.TryParse(benchArg, out int n) && n > 0 ? n : 10;
            string character = GetArg(args, "--character") ?? "IRONCLAD";
            int ascension = int.TryParse(GetArg(args, "--ascension"), out int asc) ? asc : 0;
            int seedStart = int.TryParse(GetArg(args, "--seed-start"), out int ss) ? ss : 0;
            bool strict = !HasFlag(args, "--no-strict");
            return BridgeServer.RunBenchmark(vocabPath, episodes, character, ascension, seedStart, strict);
        }

        bool serveStrict = !HasFlag(args, "--no-strict");
        bool useStdio = HasFlag(args, "--stdio");
        return BridgeServer.RunServe(vocabPath, serveStrict, useStdio);
    }

    private static string? GetArg(string[] args, string flag)
    {
        for (int i = 0; i < args.Length - 1; i++)
        {
            if (string.Equals(args[i], flag, StringComparison.OrdinalIgnoreCase))
            {
                return args[i + 1];
            }
        }
        return null;
    }

    private static bool HasFlag(string[] args, string flag)
    {
        for (int i = 0; i < args.Length; i++)
        {
            if (string.Equals(args[i], flag, StringComparison.OrdinalIgnoreCase))
            {
                return true;
            }
        }
        return false;
    }

    private static string? FindDefaultGameDir()
    {
        DirectoryInfo? dir = new DirectoryInfo(AppContext.BaseDirectory);
        while (dir != null)
        {
            string candidate = Path.Combine(dir.FullName, "third_party", "spirenet", "host", "game");
            if (File.Exists(Path.Combine(candidate, "sts2.dll")))
            {
                return candidate;
            }
            dir = dir.Parent;
        }
        return null;
    }
}
