using System;
using System.Collections.Generic;

namespace Sts2Rl.Inference;

public readonly record struct CoopYieldDecision(
    bool ShouldYield,
    int TeammateActionIndex,
    int TeammateSeat,
    float TeammateProb,
    int LocalBestAction,
    float[] LocalProbabilities,
    long RemainingWaitMs,
    bool TimedOut);

/// <summary>
/// Pure-.NET co-op turn-order coordination guard ("Co-op Yield").
/// Evaluates joint multi-seat probabilities from the co-op model and temporarily pauses local auto-play
/// when the model strongly prefers an active teammate to play a buff/debuff/support card or potion first
/// (or before the local seat ends turn while an active teammate still has high-priority plays).
/// Includes anti-deadlock timeout tracking so an AFK or disagreeing human teammate never stalls the AI.
/// </summary>
public sealed class CoopYieldGuard
{
    public const float DefaultMinTeammateProb = 0.20f;
    public const float DefaultEndTurnYieldMinProb = 0.25f;
    public const float DefaultLeadRatio = 1.15f;
    public const long DefaultTimeoutMs = 6500;

    private readonly float _minTeammateProb;
    private readonly float _endTurnYieldMinProb;
    private readonly float _leadRatio;
    private readonly long _timeoutMs;

    private ulong _turnKey;
    private bool _hasWait;
    private ulong _waitStateHash;
    private long _waitStartedAtMs;
    private readonly HashSet<ulong> _timedOutStates = new();

    public CoopYieldGuard(
        float minTeammateProb = DefaultMinTeammateProb,
        float endTurnYieldMinProb = DefaultEndTurnYieldMinProb,
        float leadRatio = DefaultLeadRatio,
        long timeoutMs = DefaultTimeoutMs)
    {
        _minTeammateProb = minTeammateProb;
        _endTurnYieldMinProb = endTurnYieldMinProb;
        _leadRatio = leadRatio;
        _timeoutMs = Math.Max(500, timeoutMs);
    }

    public void Reset()
    {
        _turnKey = 0;
        _hasWait = false;
        _waitStateHash = 0;
        _waitStartedAtMs = 0;
        _timedOutStates.Clear();
    }

    public CoopYieldDecision Evaluate(
        int localSeat,
        ReadOnlySpan<int> actionSeats,
        ReadOnlySpan<bool> actionIsEndTurn,
        ReadOnlySpan<bool> actionIsYieldableTeammateMove,
        ReadOnlySpan<float> jointProbs,
        ulong stateHash,
        ulong turnKey,
        long nowMs,
        bool yieldEnabled = true)
    {
        int n = actionSeats.Length;
        float[] localProbs = new float[n];
        int localBest = -1;
        float localBestRawProb = -1f;
        float localProbSum = 0f;

        int jointBest = -1;
        float jointBestProb = -1f;

        int bestTeammateIdx = -1;
        int bestTeammateSeat = -1;
        float bestTeammateProb = -1f;

        for (int i = 0; i < n && i < jointProbs.Length; i++)
        {
            float p = jointProbs[i];
            if (!float.IsFinite(p) || p < 0f)
            {
                p = 0f;
            }
            if (p > jointBestProb)
            {
                jointBestProb = p;
                jointBest = i;
            }
            if (actionSeats[i] == localSeat)
            {
                localProbs[i] = p;
                localProbSum += p;
                if (p > localBestRawProb)
                {
                    localBestRawProb = p;
                    localBest = i;
                }
            }
            else if (i < actionIsYieldableTeammateMove.Length && actionIsYieldableTeammateMove[i])
            {
                if (p > bestTeammateProb)
                {
                    bestTeammateProb = p;
                    bestTeammateIdx = i;
                    bestTeammateSeat = actionSeats[i];
                }
            }
        }

        if (localProbSum > 1e-9f)
        {
            float inv = 1f / localProbSum;
            for (int i = 0; i < n; i++)
            {
                if (localProbs[i] > 0f)
                {
                    localProbs[i] *= inv;
                }
            }
        }

        if (turnKey != _turnKey)
        {
            _turnKey = turnKey;
            _hasWait = false;
            _waitStateHash = 0;
            _waitStartedAtMs = 0;
            _timedOutStates.Clear();
        }

        if (!yieldEnabled || bestTeammateIdx < 0 || localBest < 0)
        {
            _hasWait = false;
            return new CoopYieldDecision(false, -1, -1, 0f, localBest, localProbs, 0, false);
        }

        bool localBestIsEndTurn = localBest < actionIsEndTurn.Length && actionIsEndTurn[localBest];
        bool teammateTopLead = jointBest == bestTeammateIdx
            && bestTeammateProb >= _minTeammateProb
            && bestTeammateProb >= MathF.Max(0f, localBestRawProb) * _leadRatio;
        bool avoidPrematureEndTurn = localBestIsEndTurn
            && bestTeammateProb >= _endTurnYieldMinProb;

        if (!teammateTopLead && !avoidPrematureEndTurn)
        {
            _hasWait = false;
            return new CoopYieldDecision(false, -1, -1, 0f, localBest, localProbs, 0, false);
        }

        if (_timedOutStates.Contains(stateHash))
        {
            _hasWait = false;
            return new CoopYieldDecision(false, bestTeammateIdx, bestTeammateSeat, bestTeammateProb, localBest, localProbs, 0, true);
        }

        if (!_hasWait || _waitStateHash != stateHash)
        {
            _hasWait = true;
            _waitStateHash = stateHash;
            _waitStartedAtMs = nowMs;
        }

        long elapsed = nowMs - _waitStartedAtMs;
        if (elapsed >= _timeoutMs)
        {
            _timedOutStates.Add(stateHash);
            _hasWait = false;
            return new CoopYieldDecision(false, bestTeammateIdx, bestTeammateSeat, bestTeammateProb, localBest, localProbs, 0, true);
        }

        return new CoopYieldDecision(
            ShouldYield: true,
            TeammateActionIndex: bestTeammateIdx,
            TeammateSeat: bestTeammateSeat,
            TeammateProb: bestTeammateProb,
            LocalBestAction: localBest,
            LocalProbabilities: localProbs,
            RemainingWaitMs: _timeoutMs - elapsed,
            TimedOut: false);
    }
}
