using System;
using System.Diagnostics;
using System.Linq;

namespace Sts2AiAutoPlay;

internal enum TickStage
{
    Scan,
    Encode,
    Hud,
}

/// <summary>Main-thread cost of the decision tick, summarized to the game log once a minute in debug builds.</summary>
internal static class TickTimings
{
    private static readonly TimeSpan ReportInterval = TimeSpan.FromSeconds(60);
    private static readonly TickStage[] Stages = Enum.GetValues<TickStage>();
    private static readonly int[] Counts = new int[Stages.Length];
    private static readonly double[] TotalMs = new double[Stages.Length];
    private static readonly double[] MaxMs = new double[Stages.Length];
    private static long _windowStart = Stopwatch.GetTimestamp();

    [Conditional("DEBUG_LOG")]
    public static void Record(TickStage stage, long startTimestamp)
    {
        double ms = Stopwatch.GetElapsedTime(startTimestamp).TotalMilliseconds;
        int i = (int)stage;
        Counts[i]++;
        TotalMs[i] += ms;
        MaxMs[i] = Math.Max(MaxMs[i], ms);

        if (Stopwatch.GetElapsedTime(_windowStart) < ReportInterval)
        {
            return;
        }

        string summary = string.Join(", ", Stages.Select(s => Counts[(int)s] == 0
            ? $"{s} -"
            : $"{s} avg {TotalMs[(int)s] / Counts[(int)s]:0.00} max {MaxMs[(int)s]:0.0} ms x{Counts[(int)s]}"));
        DebugLog.Print($"Main-thread tick cost: {summary}");
        Array.Clear(Counts);
        Array.Clear(TotalMs);
        Array.Clear(MaxMs);
        _windowStart = Stopwatch.GetTimestamp();
    }
}
