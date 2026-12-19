using System;
using System.Collections.Generic;
using System.Diagnostics;
using System.Threading.Tasks;
using Godot;
using HarmonyLib;
using MegaCrit.Sts2.Core.Entities.Players;
using MegaCrit.Sts2.Core.Modding;
using MegaCrit.Sts2.Core.Runs;
using SpireAdvisor.Advisor;
using SpireAdvisor.Decisions;
using SpireAdvisor.Game;
using SpireHost.Driver;
using Sts2Rl.Inference;
using Sts2Rl.Inference.SpireNet;

namespace Sts2AiAutoPlay;

public static partial class PlayerAiMod
{
    private static readonly Dictionary<string, SpireNetModel> SnmCache = new(StringComparer.OrdinalIgnoreCase);

    private static FrameSource? _spireFrameSource;
    private static Scanner? _spireScanner;
    private static SpireNetModel? _activeSnm;
    private static string _activeSnmKey = string.Empty;
    private static string _activeSnmTag = string.Empty;
    private static bool _spireHooksInstalled;
    private static int _spireStepId;
    private static ulong _lastSpireDispatchedHash;
    private static int _lastSpireDispatchedAction = -1;
    private static long _lastSpireDispatchedAtMs;

    private static void InitSpireNetSubsystem(ModStorage storage)
    {
        try
        {
            string? spireVocabJson = storage.ReadModFolderText("data/spirenet/vocab.json");
            if (string.IsNullOrWhiteSpace(spireVocabJson))
            {
                return;
            }

            string? engLocJson = storage.ReadModFolderText("data/spirenet/fair-localization-eng.json");

            // Resolve catalog hash from any bundled .snm model if present, else fall back to v0.114.0 catalog hash.
            int catalogHash = -1799481386;
            if (TrySwitchSpireNetModel("IRONCLAD") || TrySwitchSpireNetModel(null))
            {
                catalogHash = _activeSnm!.CatalogHash;
            }

            if (!_spireHooksInstalled)
            {
                var harmony = new Harmony("sts2rl.spireobs.capture");
                SelectionCapture.Install(harmony);
                IntentTracker.Install(harmony);
                PreviewCloneGuard.Install(harmony);
                AsyncActivityTracker.Install(harmony);
                _spireHooksInstalled = true;
            }

            _spireFrameSource = new FrameSource(spireVocabJson, catalogHash, engLocJson, FrameSource.ResetFlags);
            _spireScanner = new Scanner(_spireFrameSource);
            GD.Print($"[Sts2AiAutoPlay] SpireNet pure-.NET engine ready (vocab=0x{unchecked((uint)_spireFrameSource.Vocab.Hash):X8}, rf={_spireFrameSource.EffectiveResetFlags})");
        }
        catch (Exception ex)
        {
            GD.PrintErr($"[Sts2AiAutoPlay] SpireNet init skipped (falling back to .s2m): {ex.Message}");
            _spireFrameSource = null;
            _spireScanner = null;
        }
    }

    private static bool HasAnySpireNetModel(ModStorage storage)
    {
        foreach (string entry in storage.ListModFolder())
        {
            if (entry.EndsWith(".snm", StringComparison.OrdinalIgnoreCase))
            {
                return true;
            }
        }
        if (storage.FolderExists("models"))
        {
            foreach (string entry in storage.List("models"))
            {
                if (entry.EndsWith(".snm", StringComparison.OrdinalIgnoreCase))
                {
                    return true;
                }
            }
        }
        return false;
    }

    private static bool TrySwitchSpireNetModel(string? characterKey)
    {
        if (_storage == null)
        {
            return false;
        }

        ModStorage storage = _storage;
        (string? relPath, string displayName) = CharacterModelResolver.ResolveSnm(
            name => storage.Exists(name),
            characterKey);
        bool fromUserData = relPath != null;
        if (relPath == null)
        {
            (relPath, displayName) = CharacterModelResolver.ResolveSnm(
                name => storage.ModFolderFileExists(name),
                characterKey);
        }

        if (string.IsNullOrEmpty(relPath))
        {
            return false;
        }

        string cacheKey = (fromUserData ? "user:" : "mod:") + relPath;
        if (_activeSnm != null && string.Equals(_activeSnmKey, cacheKey, StringComparison.OrdinalIgnoreCase))
        {
            return true;
        }

        try
        {
            if (!SnmCache.TryGetValue(cacheKey, out SpireNetModel? cached))
            {
                byte[]? bytes = fromUserData
                    ? storage.ReadBytes(relPath)
                    : storage.ReadModFolderBytes(relPath);
                if (bytes == null || bytes.Length == 0)
                {
                    return false;
                }
                cached = SpireNetModel.LoadFromBytes(bytes);
                SnmCache[cacheKey] = cached;
            }

            _activeSnm = cached;
            _activeSnmKey = cacheKey;
            _activeSnmTag = $"SpireNet:{displayName}";
            _spireFrameSource?.SetResetFlags(cached.ResetFlags);
            GD.Print($"[Sts2AiAutoPlay] Active SpireNet model -> {displayName} (char={characterKey ?? "default"}, d={cached.DModel}, layers={cached.NLayers}, rf={cached.ResetFlags})");
            return true;
        }
        catch (Exception ex)
        {
            GD.PrintErr($"[Sts2AiAutoPlay] Failed loading SpireNet {displayName}: {ex.Message}");
            return false;
        }
    }

    private static void ResetSpireNetRunState()
    {
        _spireStepId = 0;
        _lastSpireDispatchedHash = 0;
        _lastSpireDispatchedAction = -1;
        _lastSpireDispatchedAtMs = 0;
        Assist.CurrentSelection = null;
    }

    /// <summary>
    /// Attempts to handle the current tick using the native pure-.NET SpireNet (.snm) engine.
    /// Returns true if SpireNet owns this run (singleplayer with matching .snm model),
    /// or false to seamlessly fall back to the .s2m engine (e.g. multiplayer co-op or non-.snm character).
    /// </summary>
    private static async Task<bool> TryStepSpireNetAsync(
        Stopwatch actionTimer,
        Stopwatch clock,
        float delaySec,
        HudStrings strings,
        Action<long> setNotReadySince,
        Func<long> getNotReadySince)
    {
        if (_spireScanner == null || _spireFrameSource == null)
        {
            return false;
        }

        RunState? run = RunManager.Instance?.DebugOnlyGetState();
        if (run == null || run.Players.Count != 1)
        {
            return false;
        }

        Player localPlayer = run.Players[0];
        string charKey = localPlayer.Character.Id.Entry;
        if (!string.Equals(_activeCharacterKey, charKey, StringComparison.OrdinalIgnoreCase) || _activeSnm == null)
        {
            if (!TrySwitchSpireNetModel(charKey))
            {
                return false;
            }
            _activeCharacterKey = charKey;
        }

        if (_activeSnm == null)
        {
            return false;
        }

        if (Assist.Running)
        {
            return true;
        }

        ScanResult scan;
        try
        {
            scan = _spireScanner.Scan();
        }
        catch (Exception ex)
        {
            _overlay?.UpdateHeader(_mode, delaySec, GuardOptions.Enabled, string.Empty);
            _overlay?.SetDecisionTransition($"Scan wait: {ex.Message}");
            return true;
        }

        if (scan.State == ScanState.NoRun || scan.State == ScanState.Multiplayer)
        {
            return scan.State != ScanState.Multiplayer;
        }

        if (scan.State == ScanState.Busy)
        {
            long now = clock.ElapsedMilliseconds;
            if (getNotReadySince() < 0) setNotReadySince(now);
            _overlay?.UpdateHeader(_mode, delaySec, GuardOptions.Enabled, string.Empty);
            if (now - getNotReadySince() >= 2000)
            {
                _overlay?.ClearRecommendations(strings.StatusWaiting);
            }
            else
            {
                _overlay?.SetDecisionTransition(strings.StatusTransition);
            }
            return true;
        }

        setNotReadySince(-1);
        Assist.CurrentSelection = scan.Selection;

        bool shouldAutoAct =
            _mode == AiModMode.AutoFullRun ||
            (_mode == AiModMode.AutoCombat && scan.Decision.Kind == DecisionKind.Combat);

        // Auto-advance unambiguous host-auto steps (e.g., single choice or free gold reward)
        if (scan.State == ScanState.Auto && scan.AutoIndex >= 0 && scan.AutoIndex < scan.Decision.Actions.Count)
        {
            if (shouldAutoAct && actionTimer.Elapsed.TotalSeconds >= delaySec || _stepOnceRequested)
            {
                _stepOnceRequested = false;
                _pendingManualActionId = -1;
                actionTimer.Restart();
                await ExecuteSpireNetActionAsync(scan.Decision, scan.AutoIndex);
            }
            return true;
        }

        if (scan.State != ScanState.Ask || scan.Decision.Actions.Count == 0)
        {
            return true;
        }

        byte[] frameBytes;
        try
        {
            frameBytes = _spireFrameSource.Encode(scan.Decision, _spireScanner.Episode, ++_spireStepId, 0);
        }
        catch (Exception ex)
        {
            _overlay?.UpdateHeader(_mode, delaySec, GuardOptions.Enabled, string.Empty);
            _overlay?.SetDecisionTransition($"Encode wait: {ex.Message}");
            return true;
        }

        ulong frameHash = FrameSource.ContentHash(frameBytes);
        SpireNetModel activeSnm = _activeSnm;
        SpireNetPrediction pred;
        double inferMs;
        try
        {
            var sw = Stopwatch.StartNew();
            pred = await Task.Run(() => activeSnm.Predict(frameBytes));
            sw.Stop();
            inferMs = sw.Elapsed.TotalMilliseconds;
        }
        catch (Exception ex)
        {
            _overlay?.UpdateHeader(_mode, delaySec, GuardOptions.Enabled, $"SpireNet err: {ex.Message}");
            return true;
        }

        if (_mode == AiModMode.Off || !RunManager.Instance!.IsInProgress)
        {
            return true;
        }

        bool showBadges = !shouldAutoAct;
        int totalFloor = run.TotalFloor;
        int maxHp = localPlayer.Creature.MaxHp;

        _overlay?.UpdateHeader(_mode, delaySec, GuardOptions.Enabled, string.Empty);
        _overlay?.UpdateSpireNetRecommendations(
            scan.Decision,
            pred,
            totalFloor,
            maxHp,
            inferMs,
            _activeSnmTag,
            _pauseBanner,
            showBadges);

        bool stepNow = _stepOnceRequested;
        int manualIdx = _pendingManualActionId;
        int chosen = pred.BestAction;
        if (stepNow && manualIdx >= 0)
        {
            if (manualIdx < scan.Decision.Actions.Count)
            {
                chosen = manualIdx;
            }
            else
            {
                _stepOnceRequested = false;
                _pendingManualActionId = -1;
                stepNow = false;
            }
        }

        long nowMs = clock.ElapsedMilliseconds;
        bool isDup = frameHash == _lastSpireDispatchedHash
            && chosen == _lastSpireDispatchedAction
            && (nowMs - _lastSpireDispatchedAtMs) < 1500;
        bool allowAutoDispatch = shouldAutoAct
            && actionTimer.Elapsed.TotalSeconds >= delaySec
            && !isDup;

        if (chosen >= 0 && chosen < scan.Decision.Actions.Count && (stepNow || allowAutoDispatch))
        {
            _stepOnceRequested = false;
            _pendingManualActionId = -1;
            actionTimer.Restart();
            _lastSpireDispatchedHash = frameHash;
            _lastSpireDispatchedAction = chosen;
            _lastSpireDispatchedAtMs = nowMs;
            await ExecuteSpireNetActionAsync(scan.Decision, chosen);
        }

        return true;
    }

    private static async Task ExecuteSpireNetActionAsync(Decision decision, int actionIndex)
    {
        _isExecuting = true;
        try
        {
            LegalAction action = decision.Actions[actionIndex];
            bool ok = await Assist.Perform(decision.Kind, action, decision.Context);
            Assist.DismissStuckHoverTips(releaseFocus: true);
            if (ok)
            {
                CircuitBreaker.RecordSuccess();
                _pauseBanner = string.Empty;
            }
            else
            {
                HandleSpireNetFailure($"Action failed ({decision.Kind} {action.Verb})");
            }
        }
        catch (Exception ex)
        {
            GD.PrintErr($"[Sts2AiAutoPlay] SpireNet action {actionIndex} threw: {ex.Message}");
            HandleSpireNetFailure(ex.Message);
        }
        finally
        {
            _isExecuting = false;
        }
    }

    private static void HandleSpireNetFailure(string message)
    {
        if (CircuitBreaker.RecordFailure(message))
        {
            if (_mode is AiModMode.AutoCombat or AiModMode.AutoFullRun)
            {
                _mode = AiModMode.Advisor;
            }
            _pauseBanner = HudStrings.Current.StatusAutoPaused(MaxConsecutiveFailures, message);
            GD.PrintErr($"[Sts2AiAutoPlay] {_pauseBanner}");
        }
    }
}
