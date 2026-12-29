using System;
using System.Diagnostics;
using System.Threading.Tasks;
using Godot;
using MegaCrit.Sts2.Core.Combat;
using MegaCrit.Sts2.Core.Modding;
using MegaCrit.Sts2.Core.Runs;
using SpireAdvisor.Decisions;
using Sts2Rl.Inference;

namespace Sts2AiAutoPlay;

/// <summary>
/// Zero-dependency STS2 Player Mod entry point.
/// Uses MegaCrit's official ModStorage API for all shipped assets and user preferences
/// (zero direct filesystem or native API access), running pure-.NET 9 SIMD SpireNet (.snm)
/// inference for solo 6-character specialists and RL fine-tuned multiplayer co-op models.
/// </summary>
[ModInitializer(nameof(Init))]
public static partial class PlayerAiMod
{
    public const string ModId = SharedModContract.AutoPlayModId;
    private const int MaxConsecutiveFailures = 5;

    private static readonly FailureCircuitBreaker CircuitBreaker = new(MaxConsecutiveFailures);
    private static readonly SaveLoadGuard SaveLoadTracker = new();
    private static readonly UxGuardOptions GuardOptions = new();

    private static ModStorage? _storage;
    private static string _activeCharacterKey = string.Empty;
    private static AiModOverlay? _overlay;
    private static string _loadError = string.Empty;
    private static string _lastLoopError = string.Empty;
    private static string _pauseBanner = string.Empty;

    private static AiModMode _mode = AiModMode.Advisor;
    private static int _delayIdx = HudPreferences.DefaultDelayPresetIndex;
    private static bool _isExecuting;
    private static bool _stepOnceRequested;
    private static int _pendingManualActionId = -1;
    private static bool _wasInRun;
    private static bool _offHudApplied;
    private static float _offLastDelaySec = -1f;
    private static string _offLastStatus = string.Empty;

    private static bool _prevF7;
    private static bool _prevF8;
    private static bool _prevF9;
    private static bool _prevF10;

    public static void Init()
    {
        try
        {
            _storage = ModStorage.For(ModId);
            Labels.Translate = key => HudLocalization.Current.ActionLabel(key);
            LoadBlacklist(_storage);
            SharedAcquisitionBlacklist.Changed += OnBlacklistChanged;
            InitSpireNetSubsystem(_storage);
            GameSettingsHook.Install();
            bool hasSpireNet = _spireScanner != null && (_activeSnm != null || HasAnySpireNetModel(_storage));
            if (!hasSpireNet)
            {
                _loadError = "Missing SpireNet model (models/<CHARACTER>.snm) or data/spirenet/vocab.json";
                GD.PrintErr($"[Sts2AiAutoPlay] {_loadError}");
            }

            Callable.From(() => { _ = MainLoopAsync(); }).CallDeferred();
        }
        catch (Exception ex)
        {
            _loadError = $"Init error: {ex.Message}";
            GD.PrintErr($"[Sts2AiAutoPlay] {ex}");
        }
    }

    private static void RequestStepOnce()
    {
        if (_mode == AiModMode.Off)
        {
            _mode = AiModMode.Advisor;
        }
        _pendingManualActionId = -1;
        _stepOnceRequested = true;
        _pauseBanner = string.Empty;
        CircuitBreaker.Reset();
        GD.Print("[Sts2AiAutoPlay] Step-once requested (F7)");
    }

    private static void RequestManualAction(int actionId)
    {
        if (actionId < 0)
        {
            return;
        }
        if (_mode == AiModMode.Off)
        {
            _mode = AiModMode.Advisor;
        }
        _pendingManualActionId = actionId;
        _stepOnceRequested = true;
        _pauseBanner = string.Empty;
        CircuitBreaker.Reset();
        GD.Print($"[Sts2AiAutoPlay] Manual action requested from HUD: {actionId}");
    }

    private static void SetMode(AiModMode targetMode)
    {
        if (_mode == targetMode)
        {
            return;
        }
        _mode = targetMode;
        _stepOnceRequested = false;
        _pendingManualActionId = -1;
        _pauseBanner = string.Empty;
        _hasIdleCombatFp = false;
        CircuitBreaker.Reset();
        SaveLoadTracker.ClearSavedAutoPause();
        if (_mode == AiModMode.Off)
        {
            _overlay?.ClearBadges();
        }
        GD.Print($"[Sts2AiAutoPlay] Mode -> {_mode}");
    }

    internal static void LoadBlacklist(ModStorage storage)
    {
        try
        {
            string? json = storage.Exists(SharedModContract.BlacklistFileName)
                ? storage.ReadText(SharedModContract.BlacklistFileName)
                : null;
            SharedAcquisitionBlacklist.Update(AcquisitionBlacklistCodec.Deserialize(json));
        }
        catch (Exception ex)
        {
            GD.PrintErr($"[Sts2AiAutoPlay] Failed to load blacklist: {ex.Message}");
            SharedAcquisitionBlacklist.Update(new AcquisitionBlacklist());
        }
    }

    internal static void SaveBlacklist(AcquisitionBlacklist blacklist)
    {
        AcquisitionBlacklist clean = blacklist.Sanitize();
        SharedAcquisitionBlacklist.Update(clean);
        try
        {
            ModStorage storage = _storage ?? ModStorage.For(ModId);
            storage.WriteText(SharedModContract.BlacklistFileName, AcquisitionBlacklistCodec.Serialize(clean));
        }
        catch (Exception ex)
        {
            GD.PrintErr($"[Sts2AiAutoPlay] Failed to save blacklist: {ex.Message}");
        }
    }

    internal static ModStorage ActiveStorage => _storage ?? ModStorage.For(ModId);

    internal static HudStyle ActiveHudStyle => _overlay?.ActiveStyle ?? AiModOverlay.ReadSavedStyle(ActiveStorage);

    internal static SpireHost.Obs.Vocab.VocabSet? ActiveVocab => _spireFrameSource?.Vocab;

    private static void OnBlacklistChanged(AcquisitionBlacklist _)
    {
        _hasIdleCombatFp = false;
        _overlay?.RefreshBlacklistUi();
    }

    private static SaveLoadSnapshot CaptureSaveLoadSnapshot()
    {
        RunManager? rm = RunManager.Instance;
        RunState? run = rm?.DebugOnlyGetState();
        CombatState? combat = CombatManager.Instance?.IsInProgress == true
            ? CombatManager.Instance.DebugOnlyGetState()
            : null;
        // NetService appears partway through loading a save; IsSingleplayerOrFakeMultiplayer throws until then.
        bool netReady = rm?.NetService != null;
        bool isRealMp = netReady && !rm!.IsSingleplayerOrFakeMultiplayer;
        bool netConnected = rm?.NetService?.IsConnected ?? true;
        bool netLoading = rm?.NetService?.IsGameLoading ?? false;
        ulong localNetId = rm?.NetService?.NetId ?? 0UL;
        return new SaveLoadSnapshot(
            RunToken: run,
            Episode: _spireScanner?.Episode ?? 0,
            CombatToken: combat,
            CombatRound: combat?.RoundNumber ?? 0,
            RoomToken: run?.CurrentRoom,
            TotalFloor: run?.TotalFloor ?? 0,
            PlayerCount: run?.Players.Count ?? 0,
            LocalNetId: localNetId,
            IsRealMultiplayer: isRealMp,
            IsNetConnected: netConnected,
            IsNetGameLoading: netLoading,
            IsCleaningUp: !netReady || rm!.IsCleaningUp || !rm.IsInProgress);
    }

    private static bool IsSaveLoadOrTransitionNow(
        object? runBefore,
        int episodeBefore,
        object? combatBefore,
        object? roomBefore,
        int floorBefore)
    {
        SaveLoadSnapshot cur = CaptureSaveLoadSnapshot();
        if (cur.IsCleaningUp
            || (cur.IsRealMultiplayer && (!cur.IsNetConnected || cur.IsNetGameLoading)))
        {
            return true;
        }
        return !SaveLoadGuard.IsStateGenerationUnchanged(
            runBefore,
            cur.RunToken,
            episodeBefore,
            cur.Episode,
            combatBefore,
            cur.CombatToken,
            roomBefore,
            cur.RoomToken,
            floorBefore,
            cur.TotalFloor);
    }

    private static bool HandleSaveLoadLifecycle(long nowMs, float delaySec, HudStrings strings)
    {
        SaveLoadSnapshot snap = CaptureSaveLoadSnapshot();
        SaveLoadEvent ev = SaveLoadTracker.Observe(snap, nowMs);
        if (ev == SaveLoadEvent.None)
        {
            return false;
        }

        if (ev == SaveLoadEvent.TransitionWait)
        {
            _stepOnceRequested = false;
            _pendingManualActionId = -1;
            CircuitBreaker.Reset();
            _overlay?.UpdateHeader(_mode, delaySec, string.Empty);
            _overlay?.SetDecisionTransition(strings.StatusTransition);
            return true;
        }

        // Real Save & Load / room reload / combat reload / co-op resync detected:
        // flush every stateful cache so pre-SL bans, draw knowledge, or stale clicks never leak into the loaded state.
        RunState? run = snap.RunToken as RunState;
        _stepOnceRequested = false;
        _pendingManualActionId = -1;
        _pauseBanner = string.Empty;
        CircuitBreaker.Reset();
        ResetSpireNetRunState();
        _spireScanner?.ResetForSaveLoad(run);
        // Sync baseline snapshot after ResetForSaveLoad (which bumps Scanner.Episode) so the next tick
        // does not re-detect our own Episode bump as another RunReloaded event.
        SaveLoadTracker.SyncSnapshot(CaptureSaveLoadSnapshot());

        if (ev is SaveLoadEvent.RunReloaded or SaveLoadEvent.MultiplayerResync or SaveLoadEvent.FloorRewound)
        {
            _activeCharacterKey = string.Empty;
        }

        if (SaveLoadTracker.TryConsumeAutoRestore((int)_mode, (int)AiModMode.Advisor, out int restored))
        {
            _mode = (AiModMode)restored;
            GD.Print($"[Sts2AiAutoPlay] SL/reload detected ({ev}); auto-restored mode -> {_mode}");
        }
        else
        {
            GD.Print($"[Sts2AiAutoPlay] SL/reload detected ({ev}); cleared caches (floor={snap.TotalFloor}, players={snap.PlayerCount}, grace={SaveLoadTracker.RemainingSettleMs(nowMs)}ms)");
        }

        return false;
    }

    private static void CycleMode()
    {
        SetMode((AiModMode)(((int)_mode + 1) % 4));
    }

    private static void StepSpeed(int delta)
    {
        _delayIdx = HudPreferences.NormalizeDelayPresetIndex(_delayIdx + delta);
        _overlay?.SaveDelayPresetIndex(_delayIdx);
        GD.Print($"[Sts2AiAutoPlay] Delay -> {HudPreferences.GetDelaySeconds(_delayIdx):0.00}s");
    }

    private static void CycleSpeed()
    {
        StepSpeed(1);
    }

    private static void PollHotkeys()
    {
        bool f7 = Input.IsKeyPressed(Key.F7);
        bool f8 = Input.IsKeyPressed(Key.F8);
        bool f9 = Input.IsKeyPressed(Key.F9);
        bool f10 = Input.IsKeyPressed(Key.F10);

        if (f7 && !_prevF7) RequestStepOnce();
        if (f8 && !_prevF8) CycleMode();
        if (f9 && !_prevF9) CycleSpeed();
        if (f10 && !_prevF10) _overlay?.ToggleCollapse();

        _prevF7 = f7;
        _prevF8 = f8;
        _prevF9 = f9;
        _prevF10 = f10;
    }

    private static async Task MainLoopAsync()
    {
        var tree = (SceneTree)Engine.GetMainLoop();
        var inferTimer = Stopwatch.StartNew();
        var actionTimer = Stopwatch.StartNew();
        var clock = Stopwatch.StartNew();
        long notReadySinceMs = -1;

        while (true)
        {
            await tree.ToSignal(tree, SceneTree.SignalName.ProcessFrame);

            try
            {
            // Keep HUD completely hidden on main menu / character select / SL cleanup; only show inside an active run.
            if (!RunManager.Instance.IsInProgress || RunManager.Instance.IsCleaningUp)
            {
                if (_wasInRun)
                {
                    _wasInRun = false;
                    _offHudApplied = false;
                    _activeCharacterKey = string.Empty;
                    _stepOnceRequested = false;
                    _pendingManualActionId = -1;
                    _pauseBanner = string.Empty;
                    notReadySinceMs = -1;
                    CircuitBreaker.Reset();
                    ResetSpireNetRunState();
                    _spireScanner?.ResetForSaveLoad(null);
                    SaveLoadTracker.OnExitedRun(clock.ElapsedMilliseconds);
                }
                _overlay?.SetVisible(false);
                continue;
            }

            if ((_overlay == null || !_overlay.IsValid) && tree.Root != null)
            {
                _overlay = new AiModOverlay(tree.Root, _storage ?? ModStorage.For(ModId));
                _delayIdx = _overlay.SavedDelayPresetIndex;
                _overlay.ModeCycleRequested += CycleMode;
                _overlay.ModeSelected += SetMode;
                _overlay.SpeedCycleRequested += CycleSpeed;
                _overlay.SpeedStepRequested += StepSpeed;
                _overlay.StepOnceRequested += RequestStepOnce;
                _overlay.ActionSelected += RequestManualAction;
            }

            _overlay?.SetVisible(true);
            PollHotkeys();
            _overlay?.Tick();

            HudStrings strings = HudLocalization.Current;
            float delaySec = HudPreferences.GetDelaySeconds(_delayIdx);
            if (!string.IsNullOrEmpty(_loadError))
            {
                _overlay?.UpdateHeader(_mode, delaySec, _loadError);
                _overlay?.ClearRecommendations(_loadError);
                continue;
            }

            if (_mode == AiModMode.Off)
            {
                _stepOnceRequested = false;
                _pendingManualActionId = -1;
                if (!_offHudApplied
                    || MathF.Abs(_offLastDelaySec - delaySec) > 0.001f
                    || !string.Equals(_offLastStatus, strings.StatusPaused, StringComparison.Ordinal))
                {
                    _offHudApplied = true;
                    _offLastDelaySec = delaySec;
                    _offLastStatus = strings.StatusPaused;
                    _overlay?.ResetWinDelta();
                    _overlay?.UpdateHeader(_mode, delaySec, strings.StatusPaused);
                    _overlay?.ClearRecommendations(strings.StatusPaused);
                }
                continue;
            }

            _offHudApplied = false;
            _wasInRun = true;

            if (HandleSaveLoadLifecycle(clock.ElapsedMilliseconds, delaySec, strings))
            {
                continue;
            }

            if (_isExecuting)
            {
                continue;
            }

            // Throttle projection & inference to ~6 Hz so game FPS stays unaffected,
            // except when user explicitly requested an immediate single step (F7).
            if (!_stepOnceRequested && inferTimer.Elapsed.TotalMilliseconds < 150.0)
            {
                continue;
            }
            inferTimer.Restart();

            if (!await TryStepSpireNetAsync(
                actionTimer,
                clock,
                delaySec,
                strings,
                v => notReadySinceMs = v,
                () => notReadySinceMs))
            {
                _overlay?.UpdateHeader(_mode, delaySec, strings.StatusWaiting);
                _overlay?.ClearRecommendations(strings.StatusWaiting);
            }
            }
            catch (Exception loopEx)
            {
                _isExecuting = false;
                // Stack trace once per distinct failure so a repeating one does not flood the log.
                string trace = loopEx.ToString();
                GD.PrintErr($"[Sts2AiAutoPlay] MainLoop tick recovered from exception: {(trace == _lastLoopError ? loopEx.Message : trace)}");
                _lastLoopError = trace;
            }
        }
    }
}
