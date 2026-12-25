using System;

namespace Sts2Rl.Inference;

/// <summary>How much the latest step moved the displayed win rate.</summary>
public sealed class WinRateDelta
{
    private float _lastPercent = float.NaN;
    private ulong? _lastState;

    /// <summary>In percentage points; NaN when the latest step left the shown win rate unchanged.</summary>
    public float Points { get; private set; } = float.NaN;

    /// <param name="state">Identifies the game state; the HUD re-evaluates an unchanged one many times a second.</param>
    public void Observe(float winProbability, ulong state)
    {
        if (!float.IsFinite(winProbability) || state == _lastState)
        {
            return;
        }

        // Compare at the HUD's one-decimal precision so the delta matches the numbers shown.
        float percent = MathF.Round(Math.Clamp(winProbability, 0f, 1f) * 100f, 1);
        Points = float.IsFinite(_lastPercent) && percent != _lastPercent ? percent - _lastPercent : float.NaN;
        _lastPercent = percent;
        _lastState = state;
    }

    /// <summary><see cref="Points"/> when it reaches the threshold, otherwise NaN.</summary>
    public float PointsAtLeast(float threshold)
        // The tolerance absorbs float error, e.g. 72.3 - 72.0 falling just short of 0.3.
        => MathF.Abs(Points) >= threshold - 0.001f ? Points : float.NaN;

    public void Reset()
    {
        _lastPercent = float.NaN;
        _lastState = null;
        Points = float.NaN;
    }

    /// <summary>
    /// Reference for a choice that must be made (upgrade, removal): the win rates of the options weighted by the
    /// policy. NaN wins are not evaluated yet; NaN is returned while they carry over 2% of the policy.
    /// </summary>
    public static float WeightedAverage(ReadOnlySpan<float> weights, ReadOnlySpan<float> wins)
    {
        float total = 0f, known = 0f, sum = 0f;
        for (int i = 0; i < wins.Length; i++)
        {
            total += weights[i];
            if (float.IsFinite(wins[i]))
            {
                known += weights[i];
                sum += weights[i] * wins[i];
            }
        }
        return known > 0f && total - known <= 0.02f * total ? sum / known : float.NaN;
    }
}
