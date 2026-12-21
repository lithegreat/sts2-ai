namespace Sts2Rl.Inference;

/// <summary>
/// Player-side inference safety guardrail flags (zero impact on RL training).
/// </summary>
public sealed class UxGuardOptions
{
    public bool Enabled { get; set; } = true;
    public bool BlockPointlessPotionDiscard { get; set; } = true;
    public bool PrioritizeFreeRewards { get; set; } = true;
    public bool BanCycleActions { get; set; } = true;
}
