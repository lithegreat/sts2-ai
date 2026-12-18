using System;
using System.Collections.Generic;
using System.Diagnostics;
using System.IO;
using System.Threading.Tasks;
using Godot;
using MegaCrit.Sts2.Core.Modding;
using MegaCrit.Sts2.Core.Runs;
using Sts2Rl.Contracts.Observation;
using Sts2Rl.Contracts.Vocab;
using Sts2Rl.GameCore;
using Sts2Rl.Inference;

namespace Sts2AiAutoPlay;

/// <summary>
/// Zero-dependency STS2 Player Mod entry point.
/// Reuses Sts2Rl.Contracts, Sts2Rl.GameCore (singleplayer + multiplayer co-op safe),
/// and Sts2Rl.Inference (pure-C# .NET 9 SIMD EntityTokenTransformer).
/// </summary>
[ModInitializer(nameof(Init))]
public static class PlayerAiMod
{
    private static readonly float[] DelayPresets = { 0.15f, 0.45f, 0.90f };
    private const int MaxConsecutiveFailures = 5;

    private static readonly Dictionary<string, S2AiModel> ModelCache = new(StringComparer.OrdinalIgnoreCase);
    private static readonly ActionDeduplicator Deduplicator = new(cooldownMs: 1500, cycleWindow: 8);
    private static readonly FailureCircuitBreaker CircuitBreaker = new(MaxConsecutiveFailures);
    private static readonly UxGuardOptions GuardOptions = new();

    private static string _modDir = string.Empty;
    private static FairPlayProjector? _projector;
    private static S2AiModel? _activeModel;
    private static string _activeModelPath = string.Empty;
    private static string _activeModelTag = string.Empty;
    private static string _activeCharacterKey = string.Empty;
    private static AiModOverlay? _overlay;
    private static string _loadError = string.Empty;
    private static string _pauseBanner = string.Empty;

    private static AiModMode _mode = AiModMode.Advisor;
    private static int _delayIdx = 1;
    private static bool _isExecuting;
    private static bool _stepOnceRequested;
    private static bool _wasInRun;

    private static bool _prevF7;
    private static bool _prevF8;
    private static bool _prevF9;
    private static bool _prevF10;

    public static void Init()
    {
        try
        {
            _modDir = Path.GetDirectoryName(typeof(PlayerAiMod).Assembly.Location)
                ?? AppContext.BaseDirectory;
            string vocabPath = Path.Combine(_modDir, "data", "vocab_v1.json");
            if (!File.Exists(vocabPath))
            {
                vocabPath = Path.Combine(_modDir, "vocab_v1.json");
            }

            VocabTable vocab = VocabTable.LoadFromFile(vocabPath);
            _projector = new FairPlayProjector(vocab);

            // Preload default model if present; per-character models under models/<CHARACTER>.s2m
            // are resolved dynamically on run entry as well.
            if (!TrySwitchModel(null, out string err))
            {
                string modelsDir = Path.Combine(_modDir, "models");
                bool hasPerCharModels = Directory.Exists(modelsDir)
                    && Directory.GetFiles(modelsDir, "*.s2m").Length > 0;
                if (!hasPerCharModels)
                {
                    _loadError = err;
                    GD.PrintErr($"[Sts2AiAutoPlay] {_loadError}");
                }
                else
                {
                    GD.Print($"[Sts2AiAutoPlay] Ready with per-character .s2m models in {modelsDir}");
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

    private static bool TrySwitchModel(string? characterKey, out string error)
    {
        error = string.Empty;
        (string? resolvedPath, string displayName) = CharacterModelResolver.Resolve(_modDir, characterKey);
        if (string.IsNullOrEmpty(resolvedPath))
        {
            error = string.IsNullOrWhiteSpace(characterKey)
                ? $"Missing model.s2m in {_modDir}"
                : $"Missing model for {characterKey} (models/{characterKey}.s2m or model.s2m)";
            return false;
        }

        if (_activeModel != null && string.Equals(_activeModelPath, resolvedPath, StringComparison.OrdinalIgnoreCase))
        {
            return true;
        }

        try
        {
            if (!ModelCache.TryGetValue(resolvedPath, out S2AiModel? cached))
            {
                cached = S2AiModel.LoadFromFile(resolvedPath);
                ModelCache[resolvedPath] = cached;
            }
            _activeModel = cached;
            _activeModelPath = resolvedPath;
            _activeModelTag = displayName;
            GD.Print($"[Sts2AiAutoPlay] Active model -> {displayName} (char={characterKey ?? "default"}, d={cached.DModel}, layers={cached.NLayers})");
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
        _stepOnceRequested = true;
        _pauseBanner = string.Empty;
        CircuitBreaker.Reset();
        GD.Print("[Sts2AiAutoPlay] Step-once requested (F7)");
    }

    private static void CycleMode()
    {
        _mode = (AiModMode)(((int)_mode + 1) % 4);
        _stepOnceRequested = false;
        _pauseBanner = string.Empty;
        CircuitBreaker.Reset();
        if (_mode == AiModMode.Off)
        {
            _overlay?.ClearBadges();
        }
        GD.Print($"[Sts2AiAutoPlay] Mode -> {_mode}");
    }

    private static void CycleSpeed()
    {
        _delayIdx = (_delayIdx + 1) % DelayPresets.Length;
        GD.Print($"[Sts2AiAutoPlay] Delay -> {DelayPresets[_delayIdx]:0.00}s");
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

        while (true)
        {
            await tree.ToSignal(tree, SceneTree.SignalName.ProcessFrame);

            if ((_overlay == null || !_overlay.IsValid) && tree.Root != null)
            {
                _overlay = new AiModOverlay(tree.Root);
                _overlay.ModeCycleRequested += CycleMode;
                _overlay.SpeedCycleRequested += CycleSpeed;
                _overlay.StepOnceRequested += RequestStepOnce;
                _overlay.GuardToggleRequested += ToggleGuard;
            }

            PollHotkeys();

            float delaySec = DelayPresets[_delayIdx];
            if (!string.IsNullOrEmpty(_loadError))
            {
                _overlay?.UpdateHeader(_mode, delaySec, GuardOptions.Enabled, _loadError);
                continue;
            }

            if (_mode == AiModMode.Off)
            {
                _stepOnceRequested = false;
                _overlay?.UpdateHeader(_mode, delaySec, GuardOptions.Enabled, "Paused (F8 mode / F7 step)");
                _overlay?.ClearRecommendations("Paused (F8 mode / F7 step)");
                continue;
            }

            if (!RunManager.Instance.IsInProgress || _projector == null)
            {
                if (_wasInRun)
                {
                    _wasInRun = false;
                    _activeCharacterKey = string.Empty;
                    _stepOnceRequested = false;
                    _pauseBanner = string.Empty;
                    Deduplicator.Reset();
                    CircuitBreaker.Reset();
                }
                _overlay?.UpdateHeader(_mode, delaySec, GuardOptions.Enabled, "Waiting for active run...");
                _overlay?.ClearRecommendations("Waiting for active run...");
                continue;
            }

            _wasInRun = true;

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
                    _stepOnceRequested = false;
                    Deduplicator.Reset();
                }
                string msg = state?.IsRunOver == true ? $"Run finished ({state.Outcome})" : "Waiting for decision...";
                _overlay?.UpdateHeader(_mode, delaySec, GuardOptions.Enabled, msg);
                _overlay?.ClearBadges();
                continue;
            }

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

            // Re-check mode/run state after async inference completes on main thread.
            if (_mode == AiModMode.Off || !RunManager.Instance.IsInProgress)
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
            long nowMs = clock.ElapsedMilliseconds;
            int chosenAction = guardResult.BestAction;
            bool allowAutoDispatch = shouldAutoAct
                && actionTimer.Elapsed.TotalSeconds >= delaySec
                && !Deduplicator.ShouldSuppressDuplicate(stateHash, chosenAction, nowMs);

            if (chosenAction >= 0 && (stepNow || allowAutoDispatch))
            {
                _stepOnceRequested = false;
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
                    GD.PrintErr($"[Sts2AiAutoPlay] Action {chosenAction} failed: {ex.Message}");
                    if (CircuitBreaker.RecordFailure(ex.Message))
                    {
                        if (_mode is AiModMode.AutoCombat or AiModMode.AutoFullRun)
                        {
                            _mode = AiModMode.Advisor;
                        }
                        _pauseBanner = $"Auto-paused ({MaxConsecutiveFailures} errors): {ex.Message}";
                        GD.PrintErr($"[Sts2AiAutoPlay] {_pauseBanner}");
                    }
                }
                finally
                {
                    _isExecuting = false;
                }
            }
        }
    }
}
