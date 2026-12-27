using System;
using System.Collections.Generic;
using static Sts2Rl.Inference.SpireNet.SpireNetSchema;

namespace Sts2Rl.Inference.SpireNet;

public readonly record struct SpireNetRoomKey(
    int Episode,
    int ActIndex,
    int TotalFloor,
    int CurRow,
    int CurCol,
    int RoomType);

/// <summary>
/// Stateless-policy loop breaker and action-ban merger for pure-.NET SpireNet inference
/// (mirrors spire/cycle.py path semantics, adapted for polled real-time UI).
/// </summary>
public sealed class SpireNetCycleGuard
{
    public const int KindCombat = 2;
    public const int KindCrystal = 12;
    public const int KindTerminal = 13;

    private SpireNetRoomKey? _room;
    private readonly List<(ulong StateHash, int ActionIndex)> _path = new();
    private readonly Dictionary<ulong, int> _pathPos = new();
    private readonly Dictionary<ulong, HashSet<int>> _bans = new();

    private bool _hasPendingDispatch;
    private ulong _pendingDispatchHash;
    private int _pendingDispatchAction = -1;
    private bool _pendingDispatchIsMenu;

    public void Reset()
    {
        _room = null;
        _path.Clear();
        _pathPos.Clear();
        _bans.Clear();
        ClearPendingDispatch();
    }

    private void ClearPendingDispatch()
    {
        _hasPendingDispatch = false;
        _pendingDispatchHash = 0;
        _pendingDispatchAction = -1;
        _pendingDispatchIsMenu = false;
    }

    private static bool IsMenuDecision(bool inCombat, int kind)
        => !inCombat && kind != KindCombat && kind != KindCrystal && kind != KindTerminal && kind != 0;

    /// <summary>
    /// Observes the current decision frame before inference and returns the safe set of
    /// banned action indices (guaranteed to leave at least 1 legal action when nActions > 0).
    /// </summary>
    public int[] Observe(
        ulong frameHash,
        SpireNetRoomKey room,
        bool inCombat,
        int kind,
        int nActions,
        IReadOnlyList<int>? extraBans = null)
    {
        if (_room != room)
        {
            Reset();
            _room = room;
        }

        bool isMenu = IsMenuDecision(inCombat, kind);

        // Commit a previously dispatched menu transition once the state actually changes.
        if (_hasPendingDispatch && frameHash != _pendingDispatchHash)
        {
            if (_pendingDispatchIsMenu && _pendingDispatchAction >= 0)
            {
                if (!_pathPos.ContainsKey(_pendingDispatchHash))
                {
                    _pathPos[_pendingDispatchHash] = _path.Count;
                    _path.Add((_pendingDispatchHash, _pendingDispatchAction));
                }
            }
            ClearPendingDispatch();
        }

        if (!isMenu)
        {
            _path.Clear();
            _pathPos.Clear();
            return FilterBans(null, extraBans, nActions);
        }

        // If we returned to an already-visited state on the current menu path,
        // ban the action that originally left this state and unwind the closed loop.
        if (_pathPos.TryGetValue(frameHash, out int loopIdx))
        {
            int cyclingAction = _path[loopIdx].ActionIndex;
            if (cyclingAction >= 0 && cyclingAction < nActions)
            {
                if (!_bans.TryGetValue(frameHash, out HashSet<int>? stateBans))
                {
                    stateBans = new HashSet<int>();
                    _bans[frameHash] = stateBans;
                }
                stateBans.Add(cyclingAction);
            }

            for (int i = loopIdx; i < _path.Count; i++)
            {
                _pathPos.Remove(_path[i].StateHash);
            }
            _path.RemoveRange(loopIdx, _path.Count - loopIdx);
        }

        _bans.TryGetValue(frameHash, out HashSet<int>? cycleBans);
        return FilterBans(cycleBans, extraBans, nActions);
    }

    /// <summary>
    /// Records an action dispatched on the current frame (committed to the menu path once the state advances).
    /// </summary>
    public void RecordDispatched(ulong frameHash, int actionIndex, bool inCombat, int kind)
    {
        if (actionIndex < 0)
        {
            return;
        }
        _hasPendingDispatch = true;
        _pendingDispatchHash = frameHash;
        _pendingDispatchAction = actionIndex;
        _pendingDispatchIsMenu = IsMenuDecision(inCombat, kind);
    }

    /// <summary>
    /// Filters UX extra bans without mutating cycle-guard state (e.g. for co-op preview frames),
    /// always leaving at least one legal action unmasked.
    /// </summary>
    public static int[] FilterExtraBans(IReadOnlyList<int>? extraBans, int nActions) =>
        FilterBans(null, extraBans, nActions);

    /// <summary>
    /// Merges cycle bans (higher priority) and UX extra bans (lower priority) while ensuring
    /// at least one legal action always remains unmasked.
    /// </summary>
    private static int[] FilterBans(HashSet<int>? cycleBans, IReadOnlyList<int>? extraBans, int nActions)
    {
        if (nActions <= 1)
        {
            return Array.Empty<int>();
        }

        var merged = new List<int>(8);
        if (cycleBans != null)
        {
            foreach (int a in cycleBans)
            {
                if (a >= 0 && a < nActions && !merged.Contains(a))
                {
                    merged.Add(a);
                }
            }
        }
        if (merged.Count >= nActions)
        {
            // Never mask every legal action.
            return Array.Empty<int>();
        }

        if (extraBans != null)
        {
            for (int i = 0; i < extraBans.Count; i++)
            {
                int a = extraBans[i];
                if (a >= 0 && a < nActions && !merged.Contains(a))
                {
                    if (merged.Count + 1 >= nActions)
                    {
                        break;
                    }
                    merged.Add(a);
                }
            }
        }

        return merged.Count == 0 ? Array.Empty<int>() : merged.ToArray();
    }

    public static SpireNetRoomKey ExtractRoomKey(SpireNetFrame frame, int episodeId) => new(
        Episode: episodeId,
        ActIndex: frame.GetGlobal(8),    // G.ACT_INDEX
        TotalFloor: frame.GetGlobal(GTotalFloor),
        CurRow: frame.GetGlobal(GCurRow),
        CurCol: frame.GetGlobal(14),     // G.CUR_COL
        RoomType: frame.GetGlobal(15));  // G.ROOM_TYPE
}
