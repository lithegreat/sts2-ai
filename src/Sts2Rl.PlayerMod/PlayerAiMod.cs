using System;
using System.Collections.Generic;
using System.Diagnostics;
using System.Threading.Tasks;
using Godot;
using MegaCrit.Sts2.Core.Combat;
using MegaCrit.Sts2.Core.Modding;
using MegaCrit.Sts2.Core.Runs;
using Sts2Rl.Contracts.Observation;
using Sts2Rl.Contracts.Vocab;
using Sts2Rl.GameCore;
using Sts2Rl.Inference;

namespace Sts2AiAutoPlay;

/// <summary>
/// Zero-dependency STS2 Player Mod entry point.
/// Uses MegaCrit's official ModStorage API for all shipped assets and user preferences
/// (zero direct filesystem or native API access), reusing Sts2Rl.Contracts, Sts2Rl.GameCore
/// (singleplayer + multiplayer co-op safe), and Sts2Rl.Inference (pure-C# .NET 9 SIMD).
/// </summary>
[ModInitializer(nameof(Init))]
public static partial class PlayerAiMod
{
    public const string ModId = "Sts2AiAutoPlay";
    private const int MaxConsecutiveFailures = 5;

    private static readonly Dictionary<string, S2AiModel> ModelCache = new(StringComparer.OrdinalIgnoreCase);
    private static readonly ActionDeduplicator Deduplicator = new(cooldownMs: 1500, cycleWindow: 8);
    private static readonly FailureCircuitBreaker CircuitBreaker = new(MaxConsecutiveFailures);
    private static readonly SaveLoadGuard SaveLoadTracker = new();
    private static readonly UxGuardOptions GuardOptions = new();

    private static ModStorage? _storage;
    private static FairPlayProjector? _projector;
    private static S2AiModel? _activeModel;
    private static string _activeModelKey = string.Empty;
    private static string _activeModelTag = string.Empty;
    private static string _activeCharacterKey = string.Empty;
    private static AiModOverlay? _overlay;
    private static string _loadError = string.Empty;
    private static string _pauseBanner = string.Empty;

    private static AiModMode _mode = AiModMode.Advisor;
    private static int _delayIdx = HudPreferences.DefaultDelayPresetIndex;
    private static bool _isExecuting;
    private static bool _stepOnceRequested;
    private static int _pendingManualActionId = -1;
    private static bool _wasInRun;

    private static bool _prevF7;
    private static bool _prevF8;
    private static bool _prevF9;
    private static bool _prevF10;

    public static void Init()
    {
        try
        {
            _storage = ModStorage.For(ModId);
            InitSpireNetSubsystem(_storage);
            bool hasSpireNet = _spireScanner != null && (_activeSnm != null || HasAnySpireNetModel(_storage));

            string? vocabJson = _storage.ReadModFolderText("data/vocab_v1.json")
                ?? _storage.ReadModFolderText("vocab_v1.json");
            if (string.IsNullOrWhiteSpace(vocabJson))
            {
                if (!hasSpireNet)
                {
                    _loadError = "Missing data/vocab_v1.json in mod folder";
                    GD.PrintErr($"[Sts2AiAutoPlay] {_loadError}");
                }
            }
            else
            {
                VocabTable vocab = VocabTable.LoadFromJson(vocabJson);
                _projector = new FairPlayProjector(vocab);

                // Preload default .s2m model if present; per-character models under models/<CHARACTER>.s2m
                // (in user ModStorage or shipped mod folder) are resolved dynamically on run entry as well.
                if (!TrySwitchModel(null, out string err))
                {
                    if (!HasAnyPerCharacterModel(_storage) && !hasSpireNet)
                    {
                        _loadError = err;
                        GD.PrintErr($"[Sts2AiAutoPlay] {_loadError}");
                    }
                    else
                    {
                        GD.Print("[Sts2AiAutoPlay] Ready with per-character models");
                    }
                }
            }

            Callable.From(() => { _ = MainLoopAsync(); }).CallDeferred();
        }
        catch (Exception ex)
        {
            _loadError = $"Init error: {ex.Message}";
            GD.PrintErr($"[Sts2AiAutoPlay] {ex}");
        }
    }

    private static bool HasAnyPerCharacterModel(ModStorage storage)
    {
        foreach (string entry in storage.ListModFolder())
        {
            if (entry.EndsWith(".s2m", StringComparison.OrdinalIgnoreCase))
            {
                return true;
            }
        }
        if (storage.FolderExists("models"))
        {
            foreach (string entry in storage.List("models"))
            {
                if (entry.EndsWith(".s2m", StringComparison.OrdinalIgnoreCase))
                {
                    return true;
                }
            }
        }
        return false;
    }

    private static bool TrySwitchModel(string? characterKey, out string error)
    {
        error = string.Empty;
        if (_storage == null)
        {
            error = "ModStorage not initialized";
            return false;
        }

        ModStorage storage = _storage;
        // Prefer user-provided overrides inside ModStorage data dir, then shipped mod folder assets.
        (string? relPath, string displayName) = CharacterModelResolver.Resolve(
            name => storage.Exists(name),
            characterKey);
        bool fromUserData = relPath != null;
        if (relPath == null)
        {
            (relPath, displayName) = CharacterModelResolver.Resolve(
                name => storage.ModFolderFileExists(name),
                characterKey);
        }

        if (string.IsNullOrEmpty(relPath))
        {
            error = string.IsNullOrWhiteSpace(characterKey)
                ? "Missing model.s2m in mod folder"
                : $"Missing model for {characterKey} (models/{characterKey}.s2m or model.s2m)";
            return false;
        }

        string cacheKey = (fromUserData ? "user:" : "mod:") + relPath;
        if (_activeModel != null && string.Equals(_activeModelKey, cacheKey, StringComparison.OrdinalIgnoreCase))
        {
            return true;
        }

        try
        {
            if (!ModelCache.TryGetValue(cacheKey, out S2AiModel? cached))
            {
                byte[]? bytes = fromUserData
                    ? storage.ReadBytes(relPath)
                    : storage.ReadModFolderBytes(relPath);
                if (bytes == null || bytes.Length == 0)
                {
                    error = $"Unable to read {displayName}";
                    return false;
                }
                cached = S2AiModel.LoadFromBytes(bytes);
                ModelCache[cacheKey] = cached;
            }
            _activeModel = cached;
            _activeModelKey = cacheKey;
            _activeModelTag = displayName;
            GD.Print($"[Sts2AiAutoPlay] Active model -> {displayName} (src={(fromUserData ? "user" : "mod")}, char={characterKey ?? "default"}, d={cached.DModel}, layers={cached.NLayers})");
            return true;
        }
        catch (Exception ex)
        {
            error = $"Failed loading {displayName}: {ex.Message}";
            GD.PrintErr($"[Sts2AiAutoPlay] {error}");
            return false;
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
        CircuitBreaker.Reset();
        SaveLoadTracker.ClearSavedAutoPause();
        if (_mode == AiModMode.Off)
        {
            _overlay?.ClearBadges();
        }
        GD.Print($"[Sts2AiAutoPlay] Mode -> {_mode}");
    }

    private static SaveLoadSnapshot CaptureSaveLoadSnapshot()
    {
        RunManager? rm = RunManager.Instance;
        RunState? run = rm?.DebugOnlyGetState();
        CombatState? combat = CombatManager.Instance?.IsInProgress == true
            ? CombatManager.Instance.DebugOnlyGetState()
            : null;
        bool isRealMp = rm != null && !rm.IsSingleplayerOrFakeMultiplayer;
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
            IsCleaningUp: rm == null || rm.IsCleaningUp || !rm.IsInProgress);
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
            Deduplicator.Reset();
            CircuitBreaker.Reset();
            _overlay?.UpdateHeader(_mode, delaySec, GuardOptions.Enabled, string.Empty);
            _overlay?.SetDecisionTransition(strings.StatusTransition);
            return true;
        }

        // Real Save & Load / room reload / combat reload / co-op resync detected:
        // flush every stateful cache so pre-SL bans, draw knowledge, or stale clicks never leak into the loaded state.
        RunState? run = snap.RunToken as RunState;
        _stepOnceRequested = false;
        _pendingManualActionId = -1;
        _pauseBanner = string.Empty;
        Deduplicator.Reset();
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

    private static void ToggleGuard()
    {
        GuardOptions.Enabled = !GuardOptions.Enabled;
        GD.Print($"[Sts2AiAutoPlay] UXGuard -> {(GuardOptions.Enabled ? "ON" : "OFF")}");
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
                    _activeCharacterKey = string.Empty;
                    _stepOnceRequested = false;
                    _pendingManualActionId = -1;
                    _pauseBanner = string.Empty;
                    notReadySinceMs = -1;
                    Deduplicator.Reset();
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
                _overlay.GuardToggleRequested += ToggleGuard;
                _overlay.ActionSelected += RequestManualAction;
            }

            _overlay?.SetVisible(true);
            PollHotkeys();
            _overlay?.Tick();

            HudStrings strings = HudStrings.Current;
            float delaySec = HudPreferences.GetDelaySeconds(_delayIdx);
            if (!string.IsNullOrEmpty(_loadError))
            {
                _overlay?.UpdateHeader(_mode, delaySec, GuardOptions.Enabled, _loadError);
                _overlay?.ClearRecommendations(_loadError);
                continue;
            }

            if (_mode == AiModMode.Off)
            {
                _stepOnceRequested = false;
                _pendingManualActionId = -1;
                _overlay?.UpdateHeader(_mode, delaySec, GuardOptions.Enabled, strings.StatusPaused);
                _overlay?.ClearRecommendations(strings.StatusPaused);
                continue;
            }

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

            // Prefer native pure-.NET SpireNet (.snm) strong weights when available for the active character;
            // otherwise seamlessly fall back to the .s2m engine (e.g. multiplayer co-op or non-.snm character).
            if (await TryStepSpireNetAsync(
                actionTimer,
                clock,
                delaySec,
                strings,
                v => notReadySinceMs = v,
                () => notReadySinceMs))
            {
                continue;
            }

            if (_projector == null)
            {
                _overlay?.UpdateHeader(_mode, delaySec, GuardOptions.Enabled, strings.StatusWaiting);
                _overlay?.ClearRecommendations(strings.StatusWaiting);
                continue;
            }

            // In AutoFullRun mode, also advance non-decision intro dialogues automatically.
            if (_mode == AiModMode.AutoFullRun && FullRunActionExecutor.TryAdvanceNonDecisionUi())
            {
                actionTimer.Restart();
                continue;
            }

            ProjectedDecisionState? state;
            try
            {
                state = _projector.TryProjectCurrentState();
            }
            catch (Exception ex)
            {
                _overlay?.UpdateHeader(_mode, delaySec, GuardOptions.Enabled, $"Projection wait: {ex.Message}");
                continue;
            }

            if (state == null || state.IsRunOver || !state.IsDecisionReady)
            {
                if (state?.IsRunOver == true)
                {
                    notReadySinceMs = -1;
                    _stepOnceRequested = false;
                    _pendingManualActionId = -1;
                    Deduplicator.Reset();
                    string overMsg = strings.StatusRunFinished(state.Outcome);
                    _overlay?.UpdateHeader(_mode, delaySec, GuardOptions.Enabled, overMsg);
                    _overlay?.ClearRecommendations(overMsg);
                }
                else
                {
                    long elapsedNow = clock.ElapsedMilliseconds;
                    if (notReadySinceMs < 0)
                    {
                        notReadySinceMs = elapsedNow;
                    }
                    _overlay?.UpdateHeader(_mode, delaySec, GuardOptions.Enabled, string.Empty);
                    if (elapsedNow - notReadySinceMs >= 2000)
                    {
                        _overlay?.ClearRecommendations(strings.StatusWaiting);
                    }
                    else
                    {
                        _overlay?.SetDecisionTransition(strings.StatusTransition);
                    }
                }
                continue;
            }

            notReadySinceMs = -1;

            // Auto-switch per-character .s2m model when character changes.
            string charKey = state.LocalPlayer.Character.Id.Entry;
            if (!string.Equals(_activeCharacterKey, charKey, StringComparison.OrdinalIgnoreCase) || _activeModel == null)
            {
                _activeCharacterKey = charKey;
                if (!TrySwitchModel(charKey, out string switchErr))
                {
                    _overlay?.UpdateHeader(_mode, delaySec, GuardOptions.Enabled, switchErr);
                    _overlay?.ClearBadges();
                    continue;
                }
            }

            Deduplicator.ObserveState(state.Snapshot, out ulong stateHash);
            SaveLoadSnapshot genBeforeS2m = CaptureSaveLoadSnapshot();

            InferenceResult rawResult;
            double inferMs;
            try
            {
                // Run multi-core SIMD neural inference off the Godot main thread (0ms frame stall).
                S2AiModel activeModel = _activeModel!;
                ObservationSnapshot snapshot = state.Snapshot;
                bool[] maskCopy = (bool[])state.AuthoritativeActionMask.Clone();
                var sw = Stopwatch.StartNew();
                rawResult = await Task.Run(() => activeModel.Predict(snapshot, maskCopy, temperature: 1.0f));
                sw.Stop();
                inferMs = sw.Elapsed.TotalMilliseconds;
            }
            catch (Exception ex)
            {
                _overlay?.UpdateHeader(_mode, delaySec, GuardOptions.Enabled, $"Inference err: {ex.Message}");
                continue;
            }

            // Re-check mode/run/SL generation after async inference completes on main thread.
            if (_mode == AiModMode.Off
                || IsSaveLoadOrTransitionNow(
                    genBeforeS2m.RunToken,
                    genBeforeS2m.Episode,
                    genBeforeS2m.CombatToken,
                    genBeforeS2m.RoomToken,
                    genBeforeS2m.TotalFloor))
            {
                continue;
            }

            UxGuardResult guardResult = PlayerUxGuard.Apply(
                state.Snapshot,
                rawResult,
                state.AuthoritativeActionMask,
                stateHash,
                Deduplicator,
                GuardOptions);

            bool shouldAutoAct =
                _mode == AiModMode.AutoFullRun ||
                (_mode == AiModMode.AutoCombat && state.Snapshot.Summary.ScreenKind == ScreenKind.Combat);
            bool showBadges = !shouldAutoAct;

            _overlay?.UpdateHeader(_mode, delaySec, GuardOptions.Enabled, string.Empty);
            _overlay?.UpdateRecommendations(
                state,
                rawResult,
                guardResult,
                inferMs,
                _activeModelTag,
                _pauseBanner,
                showBadges);

            bool stepNow = _stepOnceRequested;
            int manualActionId = _pendingManualActionId;
            long nowMs = clock.ElapsedMilliseconds;

            int chosenAction = guardResult.BestAction;
            if (stepNow && manualActionId >= 0)
            {
                if (manualActionId < state.AuthoritativeActionMask.Length
                    && state.AuthoritativeActionMask[manualActionId])
                {
                    chosenAction = manualActionId;
                }
                else
                {
                    // Clicked action is no longer legal for the latest game state; ignore stale click safely.
                    _stepOnceRequested = false;
                    _pendingManualActionId = -1;
                    stepNow = false;
                }
            }

            bool allowAutoDispatch = shouldAutoAct
                && !SaveLoadTracker.IsInSettleGrace(nowMs)
                && actionTimer.Elapsed.TotalSeconds >= delaySec
                && !Deduplicator.ShouldSuppressDuplicate(stateHash, chosenAction, nowMs);

            if (chosenAction >= 0 && (stepNow || allowAutoDispatch))
            {
                _stepOnceRequested = false;
                _pendingManualActionId = -1;
                actionTimer.Restart();
                Deduplicator.RecordDispatched(stateHash, chosenAction, nowMs);
                _isExecuting = true;
                try
                {
                    await FullRunActionExecutor.ExecuteActionAsync(state, chosenAction, timeoutSec: 30.0);
                    CircuitBreaker.RecordSuccess();
                    _pauseBanner = string.Empty;
                }
                catch (Exception ex)
                {
                    if (IsSaveLoadOrTransitionNow(
                        genBeforeS2m.RunToken,
                        genBeforeS2m.Episode,
                        genBeforeS2m.CombatToken,
                        genBeforeS2m.RoomToken,
                        genBeforeS2m.TotalFloor))
                    {
                        GD.Print($"[Sts2AiAutoPlay] Ignored transient action error during SL/reload: {ex.Message}");
                    }
                    else
                    {
                        GD.PrintErr($"[Sts2AiAutoPlay] Action {chosenAction} failed: {ex.Message}");
                        if (CircuitBreaker.RecordFailure(ex.Message))
                        {
                            if (_mode is AiModMode.AutoCombat or AiModMode.AutoFullRun)
                            {
                                SaveLoadTracker.RecordAutoPause((int)_mode);
                                _mode = AiModMode.Advisor;
                            }
                            _pauseBanner = HudStrings.Current.StatusAutoPaused(MaxConsecutiveFailures, ex.Message);
                            GD.PrintErr($"[Sts2AiAutoPlay] {_pauseBanner}");
                        }
                    }
                }
                finally
                {
                    _isExecuting = false;
                }
            }
            }
            catch (Exception loopEx)
            {
                _isExecuting = false;
                GD.PrintErr($"[Sts2AiAutoPlay] MainLoop tick recovered from exception: {loopEx.GetType().Name}: {loopEx.Message}");
            }
        }
    }
}
