using System;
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

    private static FairPlayProjector? _projector;
    private static S2AiModel? _model;
    private static AiModOverlay? _overlay;
    private static string _loadError = string.Empty;

    private static AiModMode _mode = AiModMode.Advisor;
    private static int _delayIdx = 1;
    private static bool _isExecuting;

    private static bool _prevF8;
    private static bool _prevF9;
    private static bool _prevF10;

    public static void Init()
    {
        try
        {
            string modDir = Path.GetDirectoryName(typeof(PlayerAiMod).Assembly.Location)
                ?? AppContext.BaseDirectory;
            string vocabPath = Path.Combine(modDir, "data", "vocab_v1.json");
            if (!File.Exists(vocabPath))
            {
                vocabPath = Path.Combine(modDir, "vocab_v1.json");
            }
            string modelPath = Path.Combine(modDir, "model.s2m");

            VocabTable vocab = VocabTable.LoadFromFile(vocabPath);
            _projector = new FairPlayProjector(vocab);

            if (File.Exists(modelPath))
            {
                _model = S2AiModel.LoadFromFile(modelPath);
                GD.Print($"[Sts2AiAutoPlay] Loaded model.s2m (d={_model.DModel}, layers={_model.NLayers}, vocab={vocab.VocabSize})");
            }
            else
            {
                _loadError = $"Missing model.s2m in {modDir}";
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

    private static void CycleMode()
    {
        _mode = (AiModMode)(((int)_mode + 1) % 4);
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

    private static void PollHotkeys()
    {
        bool f8 = Input.IsKeyPressed(Key.F8);
        bool f9 = Input.IsKeyPressed(Key.F9);
        bool f10 = Input.IsKeyPressed(Key.F10);

        if (f8 && !_prevF8) CycleMode();
        if (f9 && !_prevF9) CycleSpeed();
        if (f10 && !_prevF10) _overlay?.ToggleCollapse();

        _prevF8 = f8;
        _prevF9 = f9;
        _prevF10 = f10;
    }

    private static async Task MainLoopAsync()
    {
        var tree = (SceneTree)Engine.GetMainLoop();
        var inferTimer = Stopwatch.StartNew();
        var actionTimer = Stopwatch.StartNew();

        while (true)
        {
            await tree.ToSignal(tree, SceneTree.SignalName.ProcessFrame);

            if ((_overlay == null || !_overlay.IsValid) && tree.Root != null)
            {
                _overlay = new AiModOverlay(tree.Root);
                _overlay.ModeCycleRequested += CycleMode;
                _overlay.SpeedCycleRequested += CycleSpeed;
            }

            PollHotkeys();

            float delaySec = DelayPresets[_delayIdx];
            if (!string.IsNullOrEmpty(_loadError))
            {
                _overlay?.UpdateHeader(_mode, delaySec, _loadError);
                continue;
            }

            if (_mode == AiModMode.Off)
            {
                _overlay?.UpdateHeader(_mode, delaySec, "Paused (press F8 for Advisor / Auto)");
                _overlay?.ClearRecommendations("Paused (press F8 for Advisor / Auto)");
                continue;
            }

            if (!RunManager.Instance.IsInProgress || _projector == null || _model == null)
            {
                _overlay?.UpdateHeader(_mode, delaySec, "Waiting for active run...");
                _overlay?.ClearRecommendations("Waiting for active run...");
                continue;
            }

            if (_isExecuting)
            {
                continue;
            }

            // Throttle projection & inference to ~6 Hz so game FPS stays unaffected.
            if (inferTimer.Elapsed.TotalMilliseconds < 150.0)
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
                _overlay?.UpdateHeader(_mode, delaySec, $"Projection wait: {ex.Message}");
                continue;
            }

            if (state == null || state.IsRunOver || !state.IsDecisionReady)
            {
                string msg = state?.IsRunOver == true ? $"Run finished ({state.Outcome})" : "Waiting for decision...";
                _overlay?.UpdateHeader(_mode, delaySec, msg);
                _overlay?.ClearBadges();
                continue;
            }

            InferenceResult result;
            double inferMs;
            try
            {
                // Run multi-core SIMD neural inference off the Godot main thread (0ms frame stall).
                S2AiModel activeModel = _model;
                ObservationSnapshot snapshot = state.Snapshot;
                bool[] maskCopy = (bool[])state.AuthoritativeActionMask.Clone();
                var sw = Stopwatch.StartNew();
                result = await Task.Run(() => activeModel.Predict(snapshot, maskCopy, temperature: 1.0f));
                sw.Stop();
                inferMs = sw.Elapsed.TotalMilliseconds;
            }
            catch (Exception ex)
            {
                _overlay?.UpdateHeader(_mode, delaySec, $"Inference err: {ex.Message}");
                continue;
            }

            // Re-check mode/run state after async inference completes on main thread.
            if (_mode == AiModMode.Off || !RunManager.Instance.IsInProgress)
            {
                continue;
            }

            bool shouldAutoAct =
                _mode == AiModMode.AutoFullRun ||
                (_mode == AiModMode.AutoCombat && state.Snapshot.Summary.ScreenKind == ScreenKind.Combat);
            bool showBadges = !shouldAutoAct;

            _overlay?.UpdateHeader(_mode, delaySec, string.Empty);
            _overlay?.UpdateRecommendations(state, result, inferMs, showBadges);

            if (shouldAutoAct && result.BestAction >= 0 && actionTimer.Elapsed.TotalSeconds >= delaySec)
            {
                actionTimer.Restart();
                _isExecuting = true;
                try
                {
                    await FullRunActionExecutor.ExecuteActionAsync(state, result.BestAction, timeoutSec: 30.0);
                }
                catch (Exception ex)
                {
                    GD.PrintErr($"[Sts2AiAutoPlay] Action {result.BestAction} failed: {ex.Message}");
                }
                finally
                {
                    _isExecuting = false;
                }
            }
        }
    }
}
