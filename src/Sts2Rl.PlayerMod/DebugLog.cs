using System.Diagnostics;
using Godot;

namespace Sts2AiAutoPlay;

/// <summary>
/// Diagnostics for builds packaged with <c>--debug</c>. In normal builds the calls, arguments included, are
/// compiled out.
/// </summary>
internal static class DebugLog
{
    [Conditional("DEBUG_LOG")]
    public static void Print(string message) => GD.Print($"[Sts2AiAutoPlay] {message}");
}
