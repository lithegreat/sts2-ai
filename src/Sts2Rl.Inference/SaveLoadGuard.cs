using System;

namespace Sts2Rl.Inference;

public enum SaveLoadEvent
{
    None = 0,
    TransitionWait = 1,
    RunReloaded = 2,
    CombatReloaded = 3,
    RoomReloaded = 4,
    FloorRewound = 5,
    MultiplayerResync = 6,
}

public readonly record struct SaveLoadSnapshot(
    object? RunToken,
    int Episode,
    object? CombatToken,
    int CombatRound,
    object? RoomToken,
    int TotalFloor,
    int PlayerCount,
    ulong LocalNetId,
    bool IsRealMultiplayer,
    bool IsNetConnected,
    bool IsNetGameLoading,
    bool IsCleaningUp);

/// <summary>
/// Pure-.NET lifecycle tracker that detects singleplayer and multiplayer teammate Save &amp; Load (SL),
/// combat/room reloads, floor rewinds, and co-op network resyncs. Provides a short post-reload settle
/// grace window (so auto-play never fires into half-synced co-op frames) and remembers any auto mode
/// that was transiently paused by a failure burst right as a teammate triggered SL.
/// </summary>
public sealed class SaveLoadGuard
{
    public const long DefaultRunReloadGraceMs = 1200;
    public const long DefaultCombatReloadGraceMs = 800;

    private bool _hasSnapshot;
    private SaveLoadSnapshot _last;
    private long _settleUntilMs;
    private bool _wasInTransition;
    private int _savedAutoModeBeforePause = -1;

    public long SettleUntilMs => _settleUntilMs;

    public bool IsInSettleGrace(long nowMs) => nowMs < _settleUntilMs;

    public long RemainingSettleMs(long nowMs) => nowMs < _settleUntilMs ? _settleUntilMs - nowMs : 0;

    public void OnExitedRun(long nowMs)
    {
        _hasSnapshot = false;
        _last = default;
        _wasInTransition = true;
        _settleUntilMs = Math.Max(_settleUntilMs, nowMs + DefaultRunReloadGraceMs);
    }

    /// <summary>
    /// Updates the baseline snapshot after the caller finishes resetting internal scanner state
    /// (for example when ResetForSaveLoad increments Scanner.Episode), preventing a self-triggering
    /// RunReloaded loop on the very next frame.
    /// </summary>
    public void SyncSnapshot(in SaveLoadSnapshot cur)
    {
        _last = cur;
        _hasSnapshot = cur.RunToken != null && !cur.IsCleaningUp;
    }

    public void RecordAutoPause(int previousAutoMode)
    {
        if (previousAutoMode >= 0)
        {
            _savedAutoModeBeforePause = previousAutoMode;
        }
    }

    public void ClearSavedAutoPause()
    {
        _savedAutoModeBeforePause = -1;
    }

    /// <summary>
    /// If auto-play was transiently downgraded to Advisor by a circuit-breaker failure burst
    /// (commonly right when a co-op host disconnects / triggers SL), returns the saved mode
    /// once on reload so auto-play resumes seamlessly when the save loads back in.
    /// </summary>
    public bool TryConsumeAutoRestore(int currentMode, int advisorMode, out int restoredMode)
    {
        if (_savedAutoModeBeforePause >= 0 && currentMode == advisorMode)
        {
            restoredMode = _savedAutoModeBeforePause;
            _savedAutoModeBeforePause = -1;
            return true;
        }
        restoredMode = currentMode;
        return false;
    }

    public SaveLoadEvent Observe(in SaveLoadSnapshot cur, long nowMs)
    {
        // 1. Cleanup / multiplayer reconnect / save-load sync transition.
        bool inTransition = cur.IsCleaningUp
            || cur.RunToken == null
            || (cur.IsRealMultiplayer && (!cur.IsNetConnected || cur.IsNetGameLoading));
        if (inTransition)
        {
            _wasInTransition = true;
            _settleUntilMs = Math.Max(_settleUntilMs, nowMs + DefaultRunReloadGraceMs);
            return SaveLoadEvent.TransitionWait;
        }

        // 2. First active frame after menu / disconnect / initial launch.
        if (!_hasSnapshot)
        {
            _last = cur;
            _hasSnapshot = true;
            if (_wasInTransition)
            {
                _wasInTransition = false;
                _settleUntilMs = Math.Max(_settleUntilMs, nowMs + DefaultRunReloadGraceMs);
                return SaveLoadEvent.RunReloaded;
            }
            return SaveLoadEvent.None;
        }

        SaveLoadEvent ev = SaveLoadEvent.None;
        long graceMs = 0;

        if (_wasInTransition)
        {
            _wasInTransition = false;
            ev = SaveLoadEvent.RunReloaded;
            graceMs = DefaultRunReloadGraceMs;
        }
        else if (!ReferenceEquals(cur.RunToken, _last.RunToken) || cur.Episode != _last.Episode)
        {
            ev = SaveLoadEvent.RunReloaded;
            graceMs = DefaultRunReloadGraceMs;
        }
        else if (cur.TotalFloor < _last.TotalFloor)
        {
            ev = SaveLoadEvent.FloorRewound;
            graceMs = DefaultRunReloadGraceMs;
        }
        else if (cur.PlayerCount != _last.PlayerCount || cur.LocalNetId != _last.LocalNetId)
        {
            ev = SaveLoadEvent.MultiplayerResync;
            graceMs = DefaultRunReloadGraceMs;
        }
        else if (cur.CombatToken != null
            && _last.CombatToken != null
            && (!ReferenceEquals(cur.CombatToken, _last.CombatToken) || cur.CombatRound < _last.CombatRound))
        {
            ev = SaveLoadEvent.CombatReloaded;
            graceMs = DefaultCombatReloadGraceMs;
        }
        else if (cur.TotalFloor == _last.TotalFloor
            && cur.RoomToken != null
            && _last.RoomToken != null
            && !ReferenceEquals(cur.RoomToken, _last.RoomToken))
        {
            ev = SaveLoadEvent.RoomReloaded;
            graceMs = DefaultCombatReloadGraceMs;
        }

        _last = cur;

        if (ev != SaveLoadEvent.None)
        {
            _settleUntilMs = Math.Max(_settleUntilMs, nowMs + graceMs);
        }

        return ev;
    }

    public static bool IsStateGenerationUnchanged(
        object? runBefore,
        object? runAfter,
        int episodeBefore,
        int episodeAfter,
        object? combatBefore,
        object? combatAfter,
        object? roomBefore,
        object? roomAfter,
        int floorBefore,
        int floorAfter)
    {
        return runBefore != null
            && ReferenceEquals(runBefore, runAfter)
            && episodeBefore == episodeAfter
            && ReferenceEquals(combatBefore, combatAfter)
            && ReferenceEquals(roomBefore, roomAfter)
            && floorBefore == floorAfter;
    }
}
