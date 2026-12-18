using System;
using System.Collections.Generic;
using System.IO;
using System.Security.Cryptography;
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
/// Deterministic decision-frame fingerprint and duplicate-dispatch / cycle guard for the
/// player-side mod. Never used in headless RL training.
/// </summary>
public sealed class ActionDeduplicator
{
    private readonly long _cooldownMs;
    private readonly int _cycleWindow;
    private readonly Queue<ulong> _recentNonCombatStates = new();
    private readonly Dictionary<ulong, HashSet<int>> _cycleBannedActions = new();

    private ScreenKind _lastScreen = ScreenKind.GameOver;
    private ushort _lastFloor = ushort.MaxValue;
    private ulong _lastDispatchedStateHash;
    private int _lastDispatchedAction = -1;
    private long _lastDispatchedAtMs;
    private bool _hasLastDispatch;

    public ActionDeduplicator(long cooldownMs = 1500, int cycleWindow = 8)
    {
        _cooldownMs = Math.Max(0, cooldownMs);
        _cycleWindow = Math.Max(2, cycleWindow);
    }

    public static ulong ComputeStateHash(ObservationSnapshot snapshot)
    {
        byte[] frame = ObservationEncoder.Encode(snapshot);
        Span<byte> digest = stackalloc byte[32];
        SHA256.HashData(frame, digest);
        return BitConverter.ToUInt64(digest);
    }

    public void Reset()
    {
        _recentNonCombatStates.Clear();
        _cycleBannedActions.Clear();
        _lastScreen = ScreenKind.GameOver;
        _lastFloor = ushort.MaxValue;
        _lastDispatchedStateHash = 0;
        _lastDispatchedAction = -1;
        _lastDispatchedAtMs = 0;
        _hasLastDispatch = false;
    }

    /// <summary>
    /// Records the latest observed canonical state. Returns true if the state advanced away
    /// from the previously dispatched state.
    /// </summary>
    public bool ObserveState(ObservationSnapshot snapshot, out ulong stateHash)
    {
        stateHash = ComputeStateHash(snapshot);
        ScreenKind screen = snapshot.Summary.ScreenKind;
        ushort floor = snapshot.Summary.TotalFloor;

        bool advanced = !_hasLastDispatch || stateHash != _lastDispatchedStateHash;
        if (advanced)
        {
            _hasLastDispatch = false;
        }

        if (screen == ScreenKind.Combat || screen != _lastScreen || floor != _lastFloor)
        {
            _recentNonCombatStates.Clear();
            _cycleBannedActions.Clear();
            _lastScreen = screen;
            _lastFloor = floor;
        }
        else if (advanced && _lastDispatchedAction >= 0 && _recentNonCombatStates.Contains(stateHash))
        {
            // Returning to an already-seen state on the same non-combat screen & floor:
            // ban the previous transition action from the source state to break A<->B loops.
            if (!_cycleBannedActions.TryGetValue(_lastDispatchedStateHash, out HashSet<int>? banned))
            {
                banned = new HashSet<int>();
                _cycleBannedActions[_lastDispatchedStateHash] = banned;
            }
            banned.Add(_lastDispatchedAction);
        }

        if (screen != ScreenKind.Combat && !_recentNonCombatStates.Contains(stateHash))
        {
            _recentNonCombatStates.Enqueue(stateHash);
            while (_recentNonCombatStates.Count > _cycleWindow)
            {
                _recentNonCombatStates.Dequeue();
            }
        }

        return advanced;
    }

    public bool ShouldSuppressDuplicate(ulong stateHash, int actionId, long nowMs)
    {
        if (!_hasLastDispatch)
        {
            return false;
        }
        if (_lastDispatchedStateHash != stateHash || _lastDispatchedAction != actionId)
        {
            return false;
        }
        return (nowMs - _lastDispatchedAtMs) < _cooldownMs;
    }

    public void RecordDispatched(ulong stateHash, int actionId, long nowMs)
    {
        _lastDispatchedStateHash = stateHash;
        _lastDispatchedAction = actionId;
        _lastDispatchedAtMs = nowMs;
        _hasLastDispatch = true;
    }

    public IReadOnlyCollection<int>? GetCycleBannedActions(ulong stateHash)
    {
        return _cycleBannedActions.TryGetValue(stateHash, out HashSet<int>? banned) ? banned : null;
    }
}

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
        if (maxConsecutiveFailures <= 0)
        {
            throw new ArgumentOutOfRangeException(nameof(maxConsecutiveFailures));
        }
        MaxConsecutiveFailures = maxConsecutiveFailures;
    }

    public bool RecordFailure(string errorMessage)
    {
        ConsecutiveFailures++;
        LastError = errorMessage ?? string.Empty;
        return IsTripped;
    }

    public void RecordSuccess()
    {
        ConsecutiveFailures = 0;
        LastError = string.Empty;
    }

    public void Reset()
    {
        ConsecutiveFailures = 0;
        LastError = string.Empty;
    }
}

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
        {
            return new UxGuardResult(rawResult.BestAction, probs, false, string.Empty);
        }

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
                if (anyRemoved && HasAnyTrue(allowed))
                {
                    reasons.Add("cycle-ban");
                }
                else if (anyRemoved)
                {
                    Array.Copy(legalMask, allowed, legalMask.Length);
                }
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
                if (candidate[act])
                {
                    candidate[act] = false;
                    removedAny = true;
                }
            }
            if (removedAny && HasAnyTrue(candidate))
            {
                allowed = candidate;
                reasons.Add("keep-potion");
            }
        }

        // 3. On a combat/room reward list (NRewardsScreen), claim strictly free Gold / Relic
        // before opening CardReward or leaving via Proceed. Standalone relic-choice screens
        // (NChooseARelicSelection: only RelicReward + Skip, no Proceed/Gold/CardReward) keep
        // Skip legal in case all offered relics have downsides.
        if (options.PrioritizeFreeRewards && snapshot.Summary.ScreenKind == ScreenKind.Reward)
        {
            bool isRewardListScreen = false;
            for (int i = 0; i < snapshot.Choices.Options.Count && i < ActionSpace.SelectOptionSlots; i++)
            {
                OptionKind kind = snapshot.Choices.Options[i].OptionKind;
                if (kind is OptionKind.Proceed or OptionKind.GoldReward or OptionKind.CardReward or OptionKind.PotionReward)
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
                    if (opt.Enabled == 1 && opt.OptionKind is OptionKind.GoldReward or OptionKind.RelicReward)
                    {
                        int act = ActionSpace.SelectOption(i);
                        if (allowed[act])
                        {
                            freeMask[act] = true;
                            freeCount++;
                        }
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
            if (!allowed[i])
            {
                probs[i] = 0f;
                continue;
            }
            sum += probs[i];
            if (probs[i] > bestProb)
            {
                bestProb = probs[i];
                bestAction = i;
            }
        }

        if (bestAction < 0)
        {
            // Safety fallback: never return an invalid action if rawResult had one.
            return new UxGuardResult(rawResult.BestAction, (float[])rawResult.Probabilities.Clone(), false, string.Empty);
        }

        if (sum > 1e-8f)
        {
            float inv = 1f / sum;
            for (int i = 0; i < probs.Length; i++)
            {
                probs[i] *= inv;
            }
        }
        else
        {
            // Uniform fallback across allowed actions if all surviving probabilities underflowed.
            int count = 0;
            for (int i = 0; i < allowed.Length; i++)
            {
                if (allowed[i])
                {
                    if (bestAction < 0) bestAction = i;
                    count++;
                }
            }
            float p = count > 0 ? 1f / count : 0f;
            for (int i = 0; i < probs.Length; i++)
            {
                probs[i] = allowed[i] ? p : 0f;
            }
        }

        bool overridden = bestAction != rawResult.BestAction;
        string reason = overridden ? string.Join(",", reasons) : string.Empty;
        return new UxGuardResult(bestAction, probs, overridden, reason);
    }

    private static bool ShouldAllowPotionDiscard(ObservationSnapshot snapshot)
    {
        bool hasOpenSlot = false;
        for (int i = 0; i < snapshot.Player.PotionSlots.Count; i++)
        {
            if (snapshot.Player.PotionSlots[i].PotionId == 0)
            {
                hasOpenSlot = true;
                break;
            }
        }
        if (hasOpenSlot)
        {
            return false;
        }

        if (snapshot.Summary.ScreenKind is ScreenKind.Reward or ScreenKind.Shop)
        {
            for (int i = 0; i < snapshot.Choices.Options.Count; i++)
            {
                OptionKind kind = snapshot.Choices.Options[i].OptionKind;
                if (kind is OptionKind.PotionReward or OptionKind.ShopPotion)
                {
                    return true;
                }
            }
        }
        return false;
    }

    private static bool HasAnyTrue(bool[] mask)
    {
        for (int i = 0; i < mask.Length; i++)
        {
            if (mask[i]) return true;
        }
        return false;
    }
}

/// <summary>
/// Resolves per-character .s2m model weights with automatic fallback to model.s2m.
/// </summary>
public static class CharacterModelResolver
{
    public static (string? ModelPath, string DisplayName) Resolve(string modDir, string? characterKey)
    {
        if (string.IsNullOrWhiteSpace(modDir))
        {
            return (null, string.Empty);
        }

        string modelsDir = Path.Combine(modDir, "models");
        if (!string.IsNullOrWhiteSpace(characterKey))
        {
            foreach (string variant in EnumerateKeyVariants(characterKey))
            {
                string[] candidates =
                {
                    Path.Combine(modelsDir, $"{variant}.s2m"),
                    Path.Combine(modelsDir, $"model_{variant}.s2m"),
                    Path.Combine(modDir, $"model_{variant}.s2m"),
                };
                foreach (string candidate in candidates)
                {
                    if (File.Exists(candidate))
                    {
                        return (candidate, Path.GetFileName(candidate));
                    }
                }
            }
        }

        string[] fallbacks =
        {
            Path.Combine(modDir, "model.s2m"),
            Path.Combine(modelsDir, "default.s2m"),
            Path.Combine(modelsDir, "model.s2m"),
        };
        foreach (string fb in fallbacks)
        {
            if (File.Exists(fb))
            {
                return (fb, Path.GetFileName(fb));
            }
        }

        return (null, string.Empty);
    }

    private static IEnumerable<string> EnumerateKeyVariants(string rawKey)
    {
        string key = rawKey.Trim();
        int dot = key.LastIndexOf('.');
        if (dot >= 0 && dot + 1 < key.Length)
        {
            key = key[(dot + 1)..];
        }
        string upper = key.ToUpperInvariant();
        string lower = key.ToLowerInvariant();
        yield return upper;
        if (!string.Equals(lower, upper, StringComparison.Ordinal))
        {
            yield return lower;
        }

        if (upper.StartsWith("THE_", StringComparison.Ordinal) && upper.Length > 4)
        {
            string trimmed = upper[4..];
            yield return trimmed;
            yield return trimmed.ToLowerInvariant();
        }
        else if (upper.Length > 0)
        {
            string prefixed = "THE_" + upper;
            yield return prefixed;
            yield return prefixed.ToLowerInvariant();
        }
    }
}
