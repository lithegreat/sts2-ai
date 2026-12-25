using System;

namespace Sts2Rl.Inference;

/// <summary>Change of the displayed win rate caused by the latest step that moved it.</summary>
public sealed class WinRateDelta
{
    private float _lastPercent = float.NaN;

    /// <summary>In percentage points; NaN until the win rate has moved once.</summary>
    public float Points { get; private set; } = float.NaN;

    public void Observe(float winProbability)
    {
        if (!float.IsFinite(winProbability))
        {
            return;
        }

        // Compare at the HUD's one-decimal precision so the delta matches the numbers shown.
        float percent = MathF.Round(Math.Clamp(winProbability, 0f, 1f) * 100f, 1);
        if (float.IsFinite(_lastPercent) && percent != _lastPercent)
        {
            Points = percent - _lastPercent;
        }
        _lastPercent = percent;
    }

    public void Reset()
    {
        _lastPercent = float.NaN;
        Points = float.NaN;
    }
}
