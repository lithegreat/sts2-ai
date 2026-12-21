using System;

namespace Sts2Rl.Inference;

/// <summary>
/// Auto-pauses player AutoPlay after consecutive execution failures.
/// </summary>
public sealed class FailureCircuitBreaker
{
    public int MaxConsecutiveFailures { get; }
    public int ConsecutiveFailures { get; private set; }
    public string LastError { get; private set; } = string.Empty;
    public bool IsTripped => ConsecutiveFailures >= MaxConsecutiveFailures;

    public FailureCircuitBreaker(int maxConsecutiveFailures = 5)
    {
        if (maxConsecutiveFailures <= 0) throw new ArgumentOutOfRangeException(nameof(maxConsecutiveFailures));
        MaxConsecutiveFailures = maxConsecutiveFailures;
    }

    public bool RecordFailure(string errorMessage)
    {
        ConsecutiveFailures++;
        LastError = errorMessage ?? string.Empty;
        return IsTripped;
    }

    public void RecordSuccess() => Reset();

    public void Reset()
    {
        ConsecutiveFailures = 0;
        LastError = string.Empty;
    }
}
