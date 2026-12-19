using System;
using System.Collections.Generic;
using Sts2Rl.Contracts.Observation;

namespace Sts2Rl.Inference;

public sealed class UxGuardOptions
{
    public bool Enabled { get; set; } = true;
    public bool BlockPointlessPotionDiscard { get; set; } = true;
    public bool PrioritizeFreeRewards { get; set; } = true;
    public bool BanCycleActions { get; set; } = true;
}

public readonly record struct UxGuardResult(
    int BestAction,
    float[] Probabilities,
    bool WasOverridden,
    string Reason);

/// <summary>
/// Lightweight, player-inference-only safety guardrails (zero impact on RL training).
/// </summary>
public static class PlayerUxGuard
{
    public static UxGuardResult Apply(
        ObservationSnapshot snapshot,
        InferenceResult rawResult,
        bool[] legalMask,
        ulong stateHash = 0,
        ActionDeduplicator? deduplicator = null,
        UxGuardOptions? options = null)
    {
        options ??= new UxGuardOptions();
        float[] probs = (float[])rawResult.Probabilities.Clone();
        if (!options.Enabled || rawResult.BestAction < 0)
            return new UxGuardResult(rawResult.BestAction, probs, false, string.Empty);

        bool[] allowed = (bool[])legalMask.Clone();
        var reasons = new List<string>(3);

        // 1. Cycle-banning: suppress actions that previously cycled back to an already-seen non-combat state.
        if (options.BanCycleActions && deduplicator != null)
        {
            IReadOnlyCollection<int>? banned = deduplicator.GetCycleBannedActions(stateHash);
            if (banned != null && banned.Count > 0)
            {
                bool anyRemoved = false;
                foreach (int act in banned)
                {
                    if (act >= 0 && act < allowed.Length && allowed[act])
                    {
                        allowed[act] = false;
                        anyRemoved = true;
                    }
                }
                if (anyRemoved && HasAnyTrue(allowed)) reasons.Add("cycle-ban");
                else if (anyRemoved) Array.Copy(legalMask, allowed, legalMask.Length);
            }
        }

        // 2. Block pointless potion discards when not swapping for an offered potion with full slots.
        if (options.BlockPointlessPotionDiscard && !ShouldAllowPotionDiscard(snapshot))
        {
            bool[] candidate = (bool[])allowed.Clone();
            bool removedAny = false;
            for (int i = 0; i < ActionSpace.DiscardPotionSpan; i++)
            {
                int act = ActionSpace.DiscardPotionStart + i;
                if (candidate[act]) { candidate[act] = false; removedAny = true; }
            }
            if (removedAny && HasAnyTrue(candidate))
            {
                allowed = candidate;
                reasons.Add("keep-potion");
            }
        }

        // 3. On a reward list screen, claim strictly free Gold / Relic before opening CardReward or leaving.
        if (options.PrioritizeFreeRewards && snapshot.Summary.ScreenKind == ScreenKind.Reward)
        {
            bool isRewardListScreen = false;
            for (int i = 0; i < snapshot.Choices.Options.Count && i < ActionSpace.SelectOptionSlots; i++)
            {
                if (snapshot.Choices.Options[i].OptionKind is OptionKind.Proceed or OptionKind.GoldReward or OptionKind.CardReward or OptionKind.PotionReward)
                {
                    isRewardListScreen = true;
                    break;
                }
            }
            if (isRewardListScreen)
            {
                bool[] freeMask = new bool[allowed.Length];
                int freeCount = 0;
                for (int i = 0; i < snapshot.Choices.Options.Count && i < ActionSpace.SelectOptionSlots; i++)
                {
                    OptionToken opt = snapshot.Choices.Options[i];
                    int act = ActionSpace.SelectOption(i);
                    if (opt.Enabled == 1 && opt.OptionKind is OptionKind.GoldReward or OptionKind.RelicReward && allowed[act])
                    {
                        freeMask[act] = true;
                        freeCount++;
                    }
                }
                if (freeCount > 0)
                {
                    allowed = freeMask;
                    reasons.Add("claim-free-reward");
                }
            }
        }

        // Re-normalize probabilities over guarded legal set.
        float sum = 0f;
        int bestAction = -1;
        float bestProb = -1f;
        for (int i = 0; i < probs.Length; i++)
        {
            if (!allowed[i]) { probs[i] = 0f; continue; }
            sum += probs[i];
            if (probs[i] > bestProb) { bestProb = probs[i]; bestAction = i; }
        }

        if (bestAction < 0)
            return new UxGuardResult(rawResult.BestAction, (float[])rawResult.Probabilities.Clone(), false, string.Empty);

        if (sum > 1e-8f)
        {
            float inv = 1f / sum;
            for (int i = 0; i < probs.Length; i++) probs[i] *= inv;
        }
        else
        {
            int count = 0;
            for (int i = 0; i < allowed.Length; i++) if (allowed[i]) count++;
            float p = count > 0 ? 1f / count : 0f;
            for (int i = 0; i < probs.Length; i++) probs[i] = allowed[i] ? p : 0f;
        }

        bool overridden = bestAction != rawResult.BestAction;
        return new UxGuardResult(bestAction, probs, overridden, overridden ? string.Join(",", reasons) : string.Empty);
    }

    private static bool ShouldAllowPotionDiscard(ObservationSnapshot snapshot)
    {
        for (int i = 0; i < snapshot.Player.PotionSlots.Count; i++)
            if (snapshot.Player.PotionSlots[i].PotionId == 0) return false;

        if (snapshot.Summary.ScreenKind is ScreenKind.Reward or ScreenKind.Shop)
        {
            for (int i = 0; i < snapshot.Choices.Options.Count; i++)
                if (snapshot.Choices.Options[i].OptionKind is OptionKind.PotionReward or OptionKind.ShopPotion) return true;
        }
        return false;
    }

    private static bool HasAnyTrue(bool[] mask)
    {
        for (int i = 0; i < mask.Length; i++) if (mask[i]) return true;
        return false;
    }
}
