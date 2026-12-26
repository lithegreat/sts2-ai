using System;
using System.Collections.Generic;
using Sts2Rl.Inference.SpireNet;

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

public enum RewardActionKind
{
    Other = 0,
    Gold = 1,
    Relic = 2,
    Card = 3,
    SpecialCard = 4,
}

public readonly record struct RewardActionInfo(int ActionIndex, RewardActionKind Kind, string RelicId = "");
public readonly record struct EventOptionActionInfo(int ActionIndex, string TextKey);
public readonly record struct CardSelectCandidateInfo(int ActionIndex, bool IsCurse);
public readonly record struct FiddleChipCandidateInfo(int ActionIndex, string CardId, bool HasSly);
public readonly record struct EnemyPoisonSnapshot(bool Alive, int Hp, int PoisonNextTurn);

public sealed class PoisonLethalContext
{
    public int EndTurnActionIndex { get; init; } = -1;
    public IReadOnlyList<EnemyPoisonSnapshot> Enemies { get; init; } = Array.Empty<EnemyPoisonSnapshot>();
    public IReadOnlyCollection<string> AllEnemyPowerIds { get; init; } = Array.Empty<string>();
    public IReadOnlyCollection<string> AlivePlayerPowerIds { get; init; } = Array.Empty<string>();
    public IReadOnlyCollection<string> PlayerRelicIds { get; init; } = Array.Empty<string>();
    public IReadOnlyCollection<string> HandCardIds { get; init; } = Array.Empty<string>();
    public IReadOnlyCollection<string> DrawCardIds { get; init; } = Array.Empty<string>();
}

/// <summary>
/// Pure managed UX guardrail rules aligned with upstream SpireAdvisor v1.9.0 ux_guard.py
/// and backed by <see cref="UxGuardTables"/>.
/// </summary>
public static class UxGuardRules
{
    public const string DollysMirrorPromptKey = "relics/DOLLYS_MIRROR.selectionScreenPrompt";
    public const string GamblingChipPromptKey = "relics/GAMBLING_CHIP.selectionScreenPrompt";
    public const string FiddleRelicId = "FIDDLE";

    /// <summary>
    /// Enforces reward claim ordering:
    /// 1) Claim BOWLER_HAT / DRAGON_FRUIT before GoldReward (unless player owns ECTOPLASM).
    /// 2) When prioritizeFreeRewards is enabled, claim Gold / Relic before CardReward / SpecialCardReward.
    /// </summary>
    public static List<int> GetRewardOrderingBans(
        IReadOnlyList<RewardActionInfo> rewards,
        IReadOnlyCollection<string> ownedRelicIds,
        bool prioritizeFreeRewards)
    {
        var bans = new List<int>();
        if (rewards.Count <= 1)
        {
            return bans;
        }

        bool hasGoldBlocker = false;
        foreach (string rid in ownedRelicIds)
        {
            if (UxGuardTables.GoldBlockingRelics.Contains(rid))
            {
                hasGoldBlocker = true;
                break;
            }
        }

        bool hasGoldBeforeRelic = false;
        bool hasUnclaimedGoldOrRelic = false;
        for (int i = 0; i < rewards.Count; i++)
        {
            RewardActionInfo r = rewards[i];
            if (r.Kind is RewardActionKind.Gold or RewardActionKind.Relic)
            {
                hasUnclaimedGoldOrRelic = true;
            }
            if (r.Kind == RewardActionKind.Relic
                && !string.IsNullOrEmpty(r.RelicId)
                && UxGuardTables.RewardRelicBeforeGoldRelics.Contains(r.RelicId))
            {
                hasGoldBeforeRelic = true;
            }
        }

        if (hasGoldBeforeRelic && !hasGoldBlocker)
        {
            for (int i = 0; i < rewards.Count; i++)
            {
                if (rewards[i].Kind == RewardActionKind.Gold)
                {
                    bans.Add(rewards[i].ActionIndex);
                }
            }
        }

        if (prioritizeFreeRewards && hasUnclaimedGoldOrRelic)
        {
            for (int i = 0; i < rewards.Count; i++)
            {
                if (rewards[i].Kind is RewardActionKind.Card or RewardActionKind.SpecialCard
                    && !bans.Contains(rewards[i].ActionIndex))
                {
                    bans.Add(rewards[i].ActionIndex);
                }
            }
        }

        return bans;
    }

    /// <summary>
    /// Bans event options in <see cref="UxGuardTables.UnsafeEventOptionKeys"/> (e.g., Trial.DoubleDown)
    /// whenever at least one other option exists.
    /// </summary>
    public static List<int> GetUnsafeEventOptionBans(IReadOnlyList<EventOptionActionInfo> options)
    {
        var bans = new List<int>();
        if (options.Count <= 1)
        {
            return bans;
        }
        for (int i = 0; i < options.Count; i++)
        {
            if (!string.IsNullOrEmpty(options[i].TextKey)
                && UxGuardTables.UnsafeEventOptionKeys.Contains(options[i].TextKey))
            {
                bans.Add(options[i].ActionIndex);
            }
        }
        return bans.Count < options.Count ? bans : new List<int>();
    }

    /// <summary>
    /// On Dolly's Mirror duplication prompt, bans duplicating Curse cards whenever any non-Curse exists.
    /// </summary>
    public static List<int> GetDollysMirrorCurseBans(
        string promptFullKey,
        IReadOnlyList<CardSelectCandidateInfo> candidates)
    {
        var bans = new List<int>();
        if (!string.Equals(promptFullKey, DollysMirrorPromptKey, StringComparison.Ordinal) || candidates.Count <= 1)
        {
            return bans;
        }
        bool hasNonCurse = false;
        for (int i = 0; i < candidates.Count; i++)
        {
            if (candidates[i].IsCurse)
            {
                bans.Add(candidates[i].ActionIndex);
            }
            else
            {
                hasNonCurse = true;
            }
        }
        return hasNonCurse ? bans : new List<int>();
    }

    /// <summary>
    /// Under Fiddle (cannot draw mid-turn), Gambling Chip discards cards and draws 0.
    /// Bans selecting cards when Confirm (0 cards) is legal and no discard-benefit relic/card (Tingsha/ToughBandages/Reflex/Tactician/Sly) exists.
    /// </summary>
    public static List<int> GetFiddleGamblingChipBans(
        string promptFullKey,
        IReadOnlyCollection<string> ownedRelicIds,
        bool hasConfirmAction,
        IReadOnlyList<FiddleChipCandidateInfo> candidates)
    {
        var bans = new List<int>();
        if (!hasConfirmAction
            || candidates.Count == 0
            || !string.Equals(promptFullKey, GamblingChipPromptKey, StringComparison.Ordinal))
        {
            return bans;
        }

        bool hasFiddle = false;
        foreach (string rid in ownedRelicIds)
        {
            if (string.Equals(rid, FiddleRelicId, StringComparison.OrdinalIgnoreCase))
            {
                hasFiddle = true;
            }
            else if (UxGuardTables.DiscardBenefitRelics.Contains(rid))
            {
                return bans;
            }
        }
        if (!hasFiddle)
        {
            return bans;
        }

        for (int i = 0; i < candidates.Count; i++)
        {
            FiddleChipCandidateInfo c = candidates[i];
            if (c.HasSly || (!string.IsNullOrEmpty(c.CardId) && UxGuardTables.DiscardBenefitCards.Contains(c.CardId)))
            {
                return new List<int>();
            }
            bans.Add(c.ActionIndex);
        }
        return bans;
    }

    /// <summary>
    /// Returns true iff every alive enemy is guaranteed to die to start-of-enemy-turn Poison
    /// with zero revive/on-death hazards, zero player end-of-turn self-damage hazards,
    /// zero counter/heal relics, and zero meta-scaling/heal cards in hand or draw pile.
    /// </summary>
    public static bool IsSafePoisonLethal(PoisonLethalContext ctx)
    {
        if (ctx.EndTurnActionIndex < 0 || ctx.Enemies.Count == 0)
        {
            return false;
        }

        bool anyAliveEnemy = false;
        for (int i = 0; i < ctx.Enemies.Count; i++)
        {
            EnemyPoisonSnapshot e = ctx.Enemies[i];
            if (!e.Alive)
            {
                continue;
            }
            anyAliveEnemy = true;
            if (e.Hp <= 0 || e.PoisonNextTurn < e.Hp)
            {
                return false;
            }
        }
        if (!anyAliveEnemy)
        {
            return false;
        }

        foreach (string pid in ctx.AllEnemyPowerIds)
        {
            if (UxGuardTables.UnsafeEnemyPowers.Contains(pid))
            {
                return false;
            }
        }
        foreach (string pid in ctx.AlivePlayerPowerIds)
        {
            if (UxGuardTables.UnsafePlayerPowers.Contains(pid))
            {
                return false;
            }
        }
        foreach (string rid in ctx.PlayerRelicIds)
        {
            if (UxGuardTables.CounterOrHealRelics.Contains(rid))
            {
                return false;
            }
        }
        foreach (string cid in ctx.HandCardIds)
        {
            if (UxGuardTables.EndTurnDamageCards.Contains(cid) || UxGuardTables.MetaOrHealCards.Contains(cid))
            {
                return false;
            }
        }
        foreach (string cid in ctx.DrawCardIds)
        {
            if (UxGuardTables.MetaOrHealCards.Contains(cid))
            {
                return false;
            }
        }
        return true;
    }

    /// <summary>
    /// Overrides prediction to EndTurn on a guaranteed safe poison-lethal turn when the policy's chosen
    /// action was PlayCard or DiscardPotion (never overrides drinking a useful potion).
    /// </summary>
    public static SpireNetPrediction ApplyPoisonLethalOverride(SpireNetPrediction pred, int endTurnIndex)
    {
        if (endTurnIndex < 0
            || endTurnIndex >= pred.Logits.Length
            || !float.IsFinite(pred.Logits[endTurnIndex])
            || pred.BestAction == endTurnIndex)
        {
            return pred;
        }

        float[] probs = new float[pred.Probabilities.Length];
        probs[endTurnIndex] = 1f;
        return new SpireNetPrediction
        {
            Logits = pred.Logits,
            Probabilities = probs,
            BestAction = endTurnIndex,
            Value = pred.Value,
            WinProbability = pred.WinProbability,
            PredictedRemainingFloors = pred.PredictedRemainingFloors,
            PredictedPostHpRatio = pred.PredictedPostHpRatio,
        };
    }

    public static Dictionary<string, int> CountMutatingRelics(IReadOnlyCollection<string> ownedRelicIds)
    {
        var counts = new Dictionary<string, int>(StringComparer.OrdinalIgnoreCase);
        foreach (string rid in ownedRelicIds)
        {
            if (UxGuardTables.CardRewardMutatingRelics.Contains(rid))
            {
                counts[rid] = counts.TryGetValue(rid, out int c) ? c + 1 : 1;
            }
        }
        return counts;
    }

    public static bool HasNewMutatingRelic(
        IReadOnlyDictionary<string, int> before,
        IReadOnlyDictionary<string, int> after)
    {
        foreach (var kv in after)
        {
            if (kv.Value > (before.TryGetValue(kv.Key, out int prev) ? prev : 0))
            {
                return true;
            }
        }
        return false;
    }
}
