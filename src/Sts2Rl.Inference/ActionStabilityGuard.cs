using System;
using System.Collections.Generic;
using Sts2Rl.Contracts.Observation;

namespace Sts2Rl.Inference;

/// <summary>
/// Deterministic decision-frame fingerprint and duplicate-dispatch / cycle guard for the player mod.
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
        // 64-bit FNV-1a followed by a SplitMix64 avalanche finalizer (deterministic, crypto-free).
        ulong hash = 14695981039346656037UL;
        for (int i = 0; i < frame.Length; i++)
        {
            hash ^= frame[i];
            hash *= 1099511628211UL;
        }
        hash ^= (ulong)frame.Length;
        hash ^= hash >> 30;
        hash *= 0xbf58476d1ce4e5b9UL;
        hash ^= hash >> 27;
        hash *= 0x94d049bb133111ebUL;
        hash ^= hash >> 31;
        return hash;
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

    public bool ObserveState(ObservationSnapshot snapshot, out ulong stateHash)
    {
        stateHash = ComputeStateHash(snapshot);
        ScreenKind screen = snapshot.Summary.ScreenKind;
        ushort floor = snapshot.Summary.TotalFloor;

        bool advanced = !_hasLastDispatch || stateHash != _lastDispatchedStateHash;
        if (advanced) _hasLastDispatch = false;

        if (screen == ScreenKind.Combat || screen != _lastScreen || floor != _lastFloor)
        {
            _recentNonCombatStates.Clear();
            _cycleBannedActions.Clear();
            _lastScreen = screen;
            _lastFloor = floor;
        }
        else if (advanced && _lastDispatchedAction >= 0 && _recentNonCombatStates.Contains(stateHash))
        {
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
            while (_recentNonCombatStates.Count > _cycleWindow) _recentNonCombatStates.Dequeue();
        }
        return advanced;
    }

    public bool ShouldSuppressDuplicate(ulong stateHash, int actionId, long nowMs)
        => _hasLastDispatch && _lastDispatchedStateHash == stateHash && _lastDispatchedAction == actionId && (nowMs - _lastDispatchedAtMs) < _cooldownMs;

    public void RecordDispatched(ulong stateHash, int actionId, long nowMs)
    {
        _lastDispatchedStateHash = stateHash;
        _lastDispatchedAction = actionId;
        _lastDispatchedAtMs = nowMs;
        _hasLastDispatch = true;
    }

    public IReadOnlyCollection<int>? GetCycleBannedActions(ulong stateHash)
        => _cycleBannedActions.TryGetValue(stateHash, out HashSet<int>? banned) ? banned : null;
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
