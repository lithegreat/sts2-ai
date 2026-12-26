using System;
using System.Collections.Generic;
using System.Diagnostics;
using System.Linq;
using System.Threading.Tasks;
using Godot;
using HarmonyLib;
using MegaCrit.Sts2.Core.Combat;
using MegaCrit.Sts2.Core.Context;
using MegaCrit.Sts2.Core.Entities.Players;
using MegaCrit.Sts2.Core.Modding;
using MegaCrit.Sts2.Core.Models;
using MegaCrit.Sts2.Core.Nodes.Events;
using MegaCrit.Sts2.Core.Nodes.GodotExtensions;
using MegaCrit.Sts2.Core.Rewards;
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
    private static readonly Dictionary<string, Task<SpireNetModel>> SnmLoads = new(StringComparer.OrdinalIgnoreCase);
    private static readonly Dictionary<string, string> SnmLoadErrors = new(StringComparer.OrdinalIgnoreCase);
    private static readonly SpireNetCycleGuard SpireCycleGuard = new();
    private static readonly SpireNetPredictionCache SpirePredictionCache = new();
    private static readonly CoopYieldGuard CoopYield = new();
    private static readonly HashSet<CardReward> SkippedCardRewards = new();

    private static FrameSource? _spireFrameSource;
    private static Scanner? _spireScanner;
    private static SpireNetModel? _activeSnm;
    private static string _activeSnmKey = string.Empty;
    private static string _activeSnmTag = string.Empty;
    private static bool _noModelForCharacter;
    private static string _snmLoadError = string.Empty;
    private static string _unsupportedRouteKey = string.Empty;
    private static string _lastWaitNote = string.Empty;
    private static readonly Dictionary<string, CardModel?> UnknownCardModels = new(StringComparer.Ordinal);
    private static readonly NeutralEvaluation Neutral = new();
    private static bool _spireHooksInstalled;
    private static int _spireStepId;
    private static ulong _lastSpireDispatchedHash;
    private static int _lastSpireDispatchedAction = -1;
    private static long _lastSpireDispatchedAtMs;
    private static RewardsSet? _trackedRewardsSet;
    private static CardReward? _lastViewedCardReward;
    private static int _trackedRelicCount;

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
            if (TrySwitchSpireNetModel("IRONCLAD", wait: true) || TrySwitchSpireNetModel(null, wait: true))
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
                DrawKnowledgeTracker.RunContextProvider = () => _spireScanner?.Context;
                DrawKnowledgeTracker.Install(harmony);
                _spireHooksInstalled = true;
            }

            _spireFrameSource = new FrameSource(spireVocabJson, catalogHash, engLocJson, FrameSource.ResetFlags);
            _spireScanner = new Scanner(_spireFrameSource);
            if (_activeSnm != null)
            {
                _spireFrameSource.SetResetFlags(_activeSnm.ResetFlags);
            }
            GD.Print($"[Sts2AiAutoPlay] SpireNet pure-.NET engine ready (vocab=0x{unchecked((uint)_spireFrameSource.Vocab.Hash):X8}, rf={_spireFrameSource.EffectiveResetFlags}, drawHooks={DrawKnowledgeTracker.IsFullyInstalled})");
            DebugLog.Print("Debug logging is enabled");
        }
        catch (Exception ex)
        {
            GD.PrintErr($"[Sts2AiAutoPlay] SpireNet init failed: {ex.Message}");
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

    /// <summary>
    /// Activates the model for a character. Unless <paramref name="wait"/> is set, weights are parsed on a
    /// worker thread and this returns false until they are ready, so switching never stalls a frame.
    /// </summary>
    private static bool TrySwitchSpireNetModel(string? characterKey, bool isMultiplayer = false, int playerCount = 1, bool wait = false)
    {
        _snmLoadError = string.Empty;
        if (_storage == null)
        {
            return false;
        }

        ModStorage storage = _storage;
        if (isMultiplayer && characterKey != null && !CharacterModelResolver.HasCharacterModel(
                name => storage.Exists(name) || storage.ModFolderFileExists(name), characterKey))
        {
            _noModelForCharacter = true;
            return false;
        }

        (string? relPath, string displayName) = isMultiplayer
            ? CharacterModelResolver.ResolveCoopSnm(name => storage.Exists(name), characterKey, playerCount)
            : CharacterModelResolver.ResolveSnm(name => storage.Exists(name), characterKey);
        bool fromUserData = relPath != null;
        if (relPath == null)
        {
            (relPath, displayName) = isMultiplayer
                ? CharacterModelResolver.ResolveCoopSnm(name => storage.ModFolderFileExists(name), characterKey, playerCount)
                : CharacterModelResolver.ResolveSnm(name => storage.ModFolderFileExists(name), characterKey);
        }

        _noModelForCharacter = string.IsNullOrEmpty(relPath);
        if (string.IsNullOrEmpty(relPath))
        {
            return false;
        }

        string cacheKey = (fromUserData ? "user:" : "mod:") + relPath;
        if (_activeSnm != null && string.Equals(_activeSnmKey, cacheKey, StringComparison.OrdinalIgnoreCase))
        {
            return true;
        }
        if (SnmLoadErrors.TryGetValue(cacheKey, out string? cachedError))
        {
            _snmLoadError = cachedError;
            return false;
        }

        try
        {
            if (!SnmCache.TryGetValue(cacheKey, out SpireNetModel? cached))
            {
                if (!SnmLoads.TryGetValue(cacheKey, out Task<SpireNetModel>? load))
                {
                    byte[]? bytes = fromUserData
                        ? storage.ReadBytes(relPath)
                        : storage.ReadModFolderBytes(relPath);
                    if (bytes == null || bytes.Length == 0)
                    {
                        _snmLoadError = $"Failed loading SpireNet {displayName}: empty model file";
                        SnmLoadErrors[cacheKey] = _snmLoadError;
                        GD.PrintErr($"[Sts2AiAutoPlay] {_snmLoadError}");
                        return false;
                    }
                    load = Task.Run(() => SpireNetModel.LoadFromBytes(bytes));
                    SnmLoads[cacheKey] = load;
                }
                if (!wait && !load.IsCompleted)
                {
                    return false;
                }
                SnmLoads.Remove(cacheKey);
                cached = load.GetAwaiter().GetResult();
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
            _snmLoadError = $"Failed loading SpireNet {displayName}: {ex.Message}";
            SnmLoadErrors[cacheKey] = _snmLoadError;
            GD.PrintErr($"[Sts2AiAutoPlay] {_snmLoadError}");
            return false;
        }
    }

    private static void ResetSpireNetRunState()
    {
        _spireStepId = 0;
        _unsupportedRouteKey = string.Empty;
        _lastSpireDispatchedHash = 0;
        _lastSpireDispatchedAction = -1;
        _lastSpireDispatchedAtMs = 0;
        _trackedRewardsSet = null;
        _lastViewedCardReward = null;
        _trackedRelicCount = 0;
        SkippedCardRewards.Clear();
        SpireCycleGuard.Reset();
        Neutral.Reset();
        CoopYield.Reset();
        Assist.CurrentSelection = null;
        _overlay?.ResetEvaluation();
    }

    private static void TrackCardRewardSkipState(Decision decision, Player localPlayer)
    {
        if (decision.Kind == DecisionKind.CardReward && decision.Context is CardRewardContext crc)
        {
            _lastViewedCardReward = crc.Reward;
            return;
        }

        if (decision.Kind == DecisionKind.Reward && decision.Context is RewardContext rc)
        {
            if (!ReferenceEquals(rc.Set, _trackedRewardsSet))
            {
                _trackedRewardsSet = rc.Set;
                _trackedRelicCount = localPlayer.Relics.Count;
                SkippedCardRewards.Clear();
                _lastViewedCardReward = null;
            }
            else
            {
                // Acquiring a new relic (e.g., Egg/Lens) on the same reward screen allows one fresh re-evaluation.
                if (localPlayer.Relics.Count > _trackedRelicCount)
                {
                    _trackedRelicCount = localPlayer.Relics.Count;
                    SkippedCardRewards.Clear();
                }

                // Returned from a CardReward screen to the same RewardsSet without picking a card -> mark skipped.
                if (_lastViewedCardReward != null)
                {
                    if (!_lastViewedCardReward.SuccessfullySelected
                        && rc.Set.Rewards.Contains(_lastViewedCardReward))
                    {
                        SkippedCardRewards.Add(_lastViewedCardReward);
                    }
                    _lastViewedCardReward = null;
                }
            }
            return;
        }

        if (decision.Kind != DecisionKind.Map)
        {
            _lastViewedCardReward = null;
        }
    }

    private static List<int> BuildSpireNetExtraBans(Decision decision, int localSeat)
    {
        var bans = new List<int>(4);
        int n = decision.Actions.Count;
        if (n <= 1)
        {
            return bans;
        }

        // 1. Always suppress re-opening CardRewards that were already opened and skipped on this RewardsSet.
        if (decision.Kind == DecisionKind.Reward && SkippedCardRewards.Count > 0)
        {
            for (int i = 0; i < n; i++)
            {
                LegalAction a = decision.Actions[i];
                if (a.Seat == localSeat
                    && a.Verb == Verb.ChooseOption
                    && a.Source.Kind == RefKind.Reward
                    && a.Source.Reward is CardReward cr
                    && SkippedCardRewards.Contains(cr))
                {
                    bans.Add(i);
                }
            }
        }

        if (!GuardOptions.Enabled)
        {
            return bans;
        }

        // 2. On Reward screen, claim unclaimed Gold / Relic rewards before opening CardReward.
        if (decision.Kind == DecisionKind.Reward && GuardOptions.PrioritizeFreeRewards)
        {
            bool hasUnclaimedGoldOrRelic = false;
            for (int i = 0; i < n; i++)
            {
                LegalAction a = decision.Actions[i];
                if (a.Verb == Verb.ChooseOption
                    && a.Source.Kind == RefKind.Reward
                    && a.Source.Reward is GoldReward or RelicReward)
                {
                    hasUnclaimedGoldOrRelic = true;
                    break;
                }
            }
            if (hasUnclaimedGoldOrRelic)
            {
                for (int i = 0; i < n; i++)
                {
                    LegalAction a = decision.Actions[i];
                    if (a.Verb == Verb.ChooseOption
                        && a.Source.Kind == RefKind.Reward
                        && a.Source.Reward is CardReward
                        && !bans.Contains(i))
                    {
                        bans.Add(i);
                    }
                }
            }
        }

        // 3. Block pointless DiscardPotion (combat / map / rest / reward without PotionReward).
        if (GuardOptions.BlockPointlessPotionDiscard)
        {
            bool allowDiscard = decision.Kind == DecisionKind.Shop || decision.Kind == DecisionKind.Event;
            if (decision.Kind == DecisionKind.Reward)
            {
                for (int i = 0; i < n; i++)
                {
                    LegalAction a = decision.Actions[i];
                    if (a.Source.Kind == RefKind.Reward && a.Source.Reward is PotionReward)
                    {
                        allowDiscard = true;
                        break;
                    }
                }
            }
            if (!allowDiscard)
            {
                for (int i = 0; i < n; i++)
                {
                    if (decision.Actions[i].Seat == localSeat
                        && decision.Actions[i].Verb == Verb.DiscardPotion
                        && !bans.Contains(i))
                    {
                        bans.Add(i);
                    }
                }
            }
        }

        // 4. Commit-select: prevent Cancel loop on out-of-combat DeckUpgrade / DeckEnchant prompts.
        if (decision.Kind == DecisionKind.CardSelect
            && decision.Context is CardSelectContext csc
            && csc.Kind is CardSelectKind.DeckUpgrade or CardSelectKind.DeckEnchant)
        {
            for (int i = 0; i < n; i++)
            {
                if (decision.Actions[i].Verb == Verb.Cancel && !bans.Contains(i))
                {
                    bans.Add(i);
                }
            }
        }

        return bans;
    }

    /// <summary>
    /// Handles the current tick using the native pure-.NET SpireNet (.snm) engine
    /// (supports both singleplayer specialists and multiplayer co-op by controlling only the local seat).
    /// </summary>
    private static string DescribeUnknownCards(IReadOnlyCollection<string> entries)
    {
        const int maxNames = 3;
        if (entries.Count == 0)
        {
            return string.Empty;
        }
        string names = string.Join(", ", entries.Take(maxNames).Select(entry =>
        {
            if (!UnknownCardModels.TryGetValue(entry, out CardModel? card))
            {
                card = ModelDb.AllCards.FirstOrDefault(c => c.Id.Entry == entry);
                UnknownCardModels[entry] = card;
            }
            return card?.Title ?? entry;
        }));
        return entries.Count > maxNames ? $"{names} (+{entries.Count - maxNames})" : names;
    }

    // Outside combat the figures come from the neutral evaluation; the recommendations stay the screen's own.
    private static SpireNetPrediction WithNeutralFigures(SpireNetPrediction screen, NeutralEvaluation.View? neutral)
    {
        if (neutral is not { ForecastOnly: false } view)
        {
            return screen;
        }
        return new SpireNetPrediction
        {
            Logits = screen.Logits,
            Probabilities = screen.Probabilities,
            BestAction = screen.BestAction,
            Value = view.Current?.Value ?? float.NaN,
            WinProbability = view.Current?.WinProbability ?? float.NaN,
            PredictedRemainingFloors = view.Current?.PredictedRemainingFloors ?? float.NaN,
            PredictedPostHpRatio = float.NaN,
        };
    }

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
        if (run == null || run.Players.Count == 0)
        {
            return false;
        }

        Player? localPlayer = ResolveLocalPlayer(run);
        if (localPlayer == null)
        {
            return false;
        }

        int playerCount = run.Players.Count;
        bool isMultiplayer = playerCount > 1;
        string charKey = localPlayer.Character.Id.Entry;
        string routeKey = isMultiplayer ? $"COOP{playerCount}:{charKey}" : charKey;
        if (!string.Equals(_activeCharacterKey, routeKey, StringComparison.OrdinalIgnoreCase) || _activeSnm == null)
        {
            if (routeKey == _unsupportedRouteKey || !TrySwitchSpireNetModel(charKey, isMultiplayer, playerCount))
            {
                if (!string.IsNullOrEmpty(_snmLoadError))
                {
                    _stepOnceRequested = false;
                    _pendingManualActionId = -1;
                    _overlay?.UpdateHeader(_mode, delaySec, _snmLoadError);
                    _overlay?.ClearRecommendations(_snmLoadError);
                    return true;
                }
                if (routeKey != _unsupportedRouteKey && !_noModelForCharacter)
                {
                    return false;
                }
                _unsupportedRouteKey = routeKey;
                _stepOnceRequested = false;
                _pendingManualActionId = -1;
                _overlay?.UpdateHeader(_mode, delaySec, strings.StatusUnsupportedCharacter);
                _overlay?.ClearRecommendations(strings.StatusUnsupportedCharacter);
                return true;
            }
            _activeCharacterKey = routeKey;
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
        bool enableCoopYieldScan = isMultiplayer && GuardOptions.Enabled;
        try
        {
            long scanStart = Stopwatch.GetTimestamp();
            scan = _spireScanner.Scan(includeTeammateActions: enableCoopYieldScan);
            TickTimings.Record(TickStage.Scan, scanStart);
        }
        catch (Exception ex)
        {
            _overlay?.UpdateHeader(_mode, delaySec, string.Empty);
            _overlay?.SetDecisionTransition($"Scan wait: {ex.Message}");
            return true;
        }

        if (scan.State == ScanState.NoRun)
        {
            return true;
        }

        if (scan.State == ScanState.Busy)
        {
            if (_mode == AiModMode.AutoFullRun
                && !SaveLoadTracker.IsInSettleGrace(clock.ElapsedMilliseconds)
                && actionTimer.Elapsed.TotalSeconds >= delaySec
                && TryAdvanceNonDecisionUi())
            {
                actionTimer.Restart();
                return true;
            }
            long now = clock.ElapsedMilliseconds;
            if (getNotReadySince() < 0) setNotReadySince(now);
            _overlay?.UpdateHeader(_mode, delaySec, string.Empty);
            bool longWait = now - getNotReadySince() >= 2000;
            // Keeps the last evaluation readable; only the recommendations are greyed out.
            _overlay?.SetDecisionTransition(longWait ? strings.StatusWaiting : strings.StatusTransition);
            if (longWait && scan.Note != _lastWaitNote)
            {
                _lastWaitNote = scan.Note;
                DebugLog.Print($"Waiting for a decision: {scan.Note}");
            }
            return true;
        }

        _lastWaitNote = string.Empty;
        setNotReadySince(-1);
        Assist.CurrentSelection = scan.Selection;

        // Runs for single-action screens too: after a choice often only "Proceed" is left.
        NeutralEvaluation.View? neutral = Neutral.Tick(_spireFrameSource, _activeSnm, scan.Decision, run, localPlayer,
            scan.LocalSeat, _spireScanner.Episode, _spireStepId);

        bool isInCombatDecision = scan.Decision.Kind == DecisionKind.Combat
            || (scan.Decision.Kind == DecisionKind.CardSelect && CombatManager.Instance?.IsInProgress == true);
        bool shouldAutoAct =
            _mode == AiModMode.AutoFullRun ||
            (_mode == AiModMode.AutoCombat && isInCombatDecision);

        // Auto-advance unambiguous host-auto steps (e.g., single choice, confirm selection, or free gold reward).
        // When not auto-acting (e.g., Advisor mode), still refresh the HUD with the single 100% action so the
        // overlay never freezes on stale buttons from the previous screen.
        if (scan.State == ScanState.Auto && scan.AutoIndex >= 0 && scan.AutoIndex < scan.Decision.Actions.Count)
        {
            int nAuto = scan.Decision.Actions.Count;
            float[] autoProbs = new float[nAuto];
            autoProbs[scan.AutoIndex] = 1.0f;
            var autoPred = new SpireNetPrediction
            {
                Logits = autoProbs,
                Probabilities = autoProbs,
                BestAction = scan.AutoIndex,
                Value = float.NaN,
                WinProbability = float.NaN,
                PredictedRemainingFloors = float.NaN,
                PredictedPostHpRatio = float.NaN,
            };
            _overlay?.UpdateHeader(_mode, delaySec, string.Empty);
            _overlay?.UpdateSpireNetRecommendations(
                scan.Decision,
                WithNeutralFigures(autoPred, neutral),
                run.TotalFloor,
                localPlayer.Creature.MaxHp,
                scan.PlayerCount,
                0.0,
                _activeSnmTag,
                _pauseBanner,
                showFloatingBadges: true,
                alertIsError: true,
                localSeat: scan.LocalSeat,
                stateKey: neutral?.State ?? 0,
                forecast: neutral?.Forecast);

            long autoNowMs = clock.ElapsedMilliseconds;
            bool allowAutoStep = shouldAutoAct
                && !SaveLoadTracker.IsInSettleGrace(autoNowMs)
                && actionTimer.Elapsed.TotalSeconds >= delaySec;
            if (allowAutoStep || _stepOnceRequested)
            {
                SaveLoadSnapshot autoGen = CaptureSaveLoadSnapshot();
                _stepOnceRequested = false;
                _pendingManualActionId = -1;
                actionTimer.Restart();
                await ExecuteSpireNetActionAsync(scan.Decision, scan.AutoIndex, scan.LocalSeat, autoGen);
            }
            return true;
        }

        if (scan.State != ScanState.Ask || scan.Decision.Actions.Count == 0)
        {
            return true;
        }

        TrackCardRewardSkipState(scan.Decision, localPlayer);

        byte[] frameBytes;
        long encodeStart = Stopwatch.GetTimestamp();
        try
        {
            frameBytes = _spireFrameSource.Encode(scan.Decision, _spireScanner.Episode, ++_spireStepId, 0);
        }
        catch (Exception ex)
        {
            _overlay?.UpdateHeader(_mode, delaySec, string.Empty);
            _overlay?.SetDecisionTransition($"Encode wait: {ex.Message}");
            return true;
        }

        ulong frameHash = FrameSource.ContentHash(frameBytes);
        SpireNetFrame parsedFrame = SpireNetFrame.Parse(frameBytes);
        SpireNetRoomKey roomKey = SpireNetCycleGuard.ExtractRoomKey(parsedFrame, _spireScanner.Episode);
        List<int> extraBans = BuildSpireNetExtraBans(scan.Decision, scan.LocalSeat);
        int[] bannedActions = SpireCycleGuard.Observe(
            frameHash,
            roomKey,
            parsedFrame.InCombat,
            parsedFrame.Kind,
            parsedFrame.NActions,
            extraBans);
        TickTimings.Record(TickStage.Encode, encodeStart);
        string unknownCards = DescribeUnknownCards(_spireFrameSource.Vocab.UnknownCards);

        SpireNetModel activeSnm = _activeSnm;
        SaveLoadSnapshot genBefore = CaptureSaveLoadSnapshot();
        SpireNetPrediction? pred;
        double inferMs;
        if (!SpirePredictionCache.TryGet(activeSnm, frameHash, bannedActions, out pred, out inferMs))
        {
            try
            {
                var sw = Stopwatch.StartNew();
                pred = await Task.Run(() => activeSnm.Predict(parsedFrame, bannedActions));
                sw.Stop();
                inferMs = sw.Elapsed.TotalMilliseconds;
            }
            catch (Exception ex)
            {
                _overlay?.UpdateHeader(_mode, delaySec, $"SpireNet err: {ex.Message}");
                return true;
            }
            SpirePredictionCache.Store(activeSnm, frameHash, bannedActions, pred, inferMs);
        }

        // Strict SL/reload generation check after async inference: never dispatch a pre-SL prediction
        // onto a newly loaded run, combat, or room (including co-op teammate-triggered SL).
        if (_mode == AiModMode.Off
            || IsSaveLoadOrTransitionNow(
                genBefore.RunToken,
                genBefore.Episode,
                genBefore.CombatToken,
                genBefore.RoomToken,
                genBefore.TotalFloor))
        {
            return true;
        }

        long nowMs = clock.ElapsedMilliseconds;
        SpireNetPrediction displayPred = pred;
        bool shouldYieldToTeammate = false;
        string bannerText = _pauseBanner;
        bool bannerIsError = true;

        if (scan.HasTeammateActions && scan.Decision.Kind == DecisionKind.Combat)
        {
            int nAct = scan.Decision.Actions.Count;
            int[] seats = new int[nAct];
            bool[] isEndTurn = new bool[nAct];
            bool[] isYieldable = new bool[nAct];
            for (int i = 0; i < nAct; i++)
            {
                LegalAction a = scan.Decision.Actions[i];
                seats[i] = a.Seat;
                isEndTurn[i] = a.Verb == Verb.EndTurn;
                isYieldable[i] = a.Seat != scan.LocalSeat && (a.Verb == Verb.PlayCard || a.Verb == Verb.UsePotion);
            }

            ulong turnKey = ((ulong)(uint)_spireScanner.Episode << 32)
                | ((ulong)(uint)run.TotalFloor << 16)
                | (uint)Math.Max(0, genBefore.CombatRound);

            CoopYieldDecision yieldRes = CoopYield.Evaluate(
                scan.LocalSeat,
                seats,
                isEndTurn,
                isYieldable,
                pred.Probabilities,
                frameHash,
                turnKey,
                nowMs,
                yieldEnabled: GuardOptions.Enabled);

            displayPred = new SpireNetPrediction
            {
                Logits = pred.Logits,
                Probabilities = yieldRes.LocalProbabilities,
                BestAction = yieldRes.LocalBestAction,
                Value = pred.Value,
                WinProbability = pred.WinProbability,
                PredictedRemainingFloors = pred.PredictedRemainingFloors,
                PredictedPostHpRatio = pred.PredictedPostHpRatio,
            };

            if (yieldRes.ShouldYield && yieldRes.TeammateActionIndex >= 0 && yieldRes.TeammateActionIndex < nAct)
            {
                shouldYieldToTeammate = true;
                if (string.IsNullOrEmpty(bannerText))
                {
                    string allyName = FormatTeammateName(run, yieldRes.TeammateSeat);
                    string allyAction = Labels.Of(scan.Decision, yieldRes.TeammateActionIndex);
                    float remainSec = MathF.Max(0.1f, yieldRes.RemainingWaitMs / 1000f);
                    bannerText = strings.StatusWaitingTeammate(allyName, allyAction, remainSec);
                    bannerIsError = false;
                }
            }
        }
        else if (scan.Decision.Kind != DecisionKind.Combat)
        {
            CoopYield.Reset();
        }

        if (unknownCards.Length > 0 && !(bannerIsError && bannerText.Length > 0))
        {
            string warning = strings.WarnUnknownCards(unknownCards);
            bannerText = bannerText.Length > 0 ? $"{bannerText}\n{warning}" : warning;
            bannerIsError = false;
        }

        // Let the HUD's Tags+ toggle control floating probability badges in all active modes (Advisor, AutoCombat, FullAuto).
        bool showBadges = true;
        int totalFloor = run.TotalFloor;
        int maxHp = localPlayer.Creature.MaxHp;

        long hudStart = Stopwatch.GetTimestamp();
        _overlay?.UpdateHeader(_mode, delaySec, string.Empty);
        _overlay?.UpdateSpireNetRecommendations(
            scan.Decision,
            WithNeutralFigures(displayPred, neutral),
            totalFloor,
            maxHp,
            scan.PlayerCount,
            inferMs,
            _activeSnmTag,
            bannerText,
            showBadges,
            bannerIsError,
            localSeat: scan.LocalSeat,
            stateKey: neutral?.State ?? frameHash,
            forecast: neutral?.Forecast);
        TickTimings.Record(TickStage.Hud, hudStart);

        bool stepNow = _stepOnceRequested;
        int manualIdx = _pendingManualActionId;
        int chosen = displayPred.BestAction;
        if (stepNow && manualIdx >= 0)
        {
            if (manualIdx < scan.Decision.Actions.Count && scan.Decision.Actions[manualIdx].Seat == scan.LocalSeat)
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

        bool isDup = frameHash == _lastSpireDispatchedHash
            && chosen == _lastSpireDispatchedAction
            && (nowMs - _lastSpireDispatchedAtMs) < 1500;
        bool allowAutoDispatch = shouldAutoAct
            && !shouldYieldToTeammate
            && !SaveLoadTracker.IsInSettleGrace(nowMs)
            && actionTimer.Elapsed.TotalSeconds >= delaySec
            && !isDup;

        if (chosen >= 0
            && chosen < scan.Decision.Actions.Count
            && scan.Decision.Actions[chosen].Seat == scan.LocalSeat
            && (stepNow || allowAutoDispatch))
        {
            _stepOnceRequested = false;
            _pendingManualActionId = -1;
            actionTimer.Restart();
            _lastSpireDispatchedHash = frameHash;
            _lastSpireDispatchedAction = chosen;
            _lastSpireDispatchedAtMs = nowMs;
            SpireCycleGuard.RecordDispatched(frameHash, chosen, parsedFrame.InCombat, parsedFrame.Kind);
            if (scan.Decision.Kind == DecisionKind.CardReward
                && scan.Decision.Context is CardRewardContext skipCtx
                && scan.Decision.Actions[chosen].Source.Kind == RefKind.CardRewardAlt
                && string.Equals(scan.Decision.Actions[chosen].Source.CardRewardAlt.OptionId, "Skip", StringComparison.OrdinalIgnoreCase))
            {
                SkippedCardRewards.Add(skipCtx.Reward);
            }
            await ExecuteSpireNetActionAsync(scan.Decision, chosen, scan.LocalSeat, genBefore);
        }

        return true;
    }

    private static string FormatTeammateName(RunState run, int seat)
    {
        if (seat >= 0 && seat < run.Players.Count)
        {
            try
            {
                string localized = run.Players[seat].Character.Title.GetFormattedText();
                if (!string.IsNullOrWhiteSpace(localized))
                {
                    return localized;
                }
            }
            catch
            {
                // Fall back to character entry ID below.
            }
            return run.Players[seat].Character.Id.Entry;
        }
        return $"P{seat + 1}";
    }

    private static async Task ExecuteSpireNetActionAsync(Decision decision, int actionIndex, int localSeat, SaveLoadSnapshot genBefore)
    {
        if (actionIndex < 0 || actionIndex >= decision.Actions.Count)
        {
            return;
        }
        LegalAction action = decision.Actions[actionIndex];
        if (action.Seat != localSeat)
        {
            // Hard safety invariant: never execute a remote teammate's action on the local client.
            return;
        }

        _isExecuting = true;
        try
        {
            bool ok = await Assist.Perform(decision.Kind, action, decision.Context);
            Assist.DismissStuckHoverTips(releaseFocus: true);
            if (ok)
            {
                CircuitBreaker.RecordSuccess();
                _pauseBanner = string.Empty;
            }
            else if (IsSaveLoadOrTransitionNow(
                genBefore.RunToken,
                genBefore.Episode,
                genBefore.CombatToken,
                genBefore.RoomToken,
                genBefore.TotalFloor))
            {
                GD.Print($"[Sts2AiAutoPlay] Ignored transient action failure during SL/reload ({decision.Kind} {action.Verb})");
            }
            else
            {
                HandleSpireNetFailure($"Action failed ({decision.Kind} {action.Verb})");
            }
        }
        catch (Exception ex)
        {
            if (IsSaveLoadOrTransitionNow(
                genBefore.RunToken,
                genBefore.Episode,
                genBefore.CombatToken,
                genBefore.RoomToken,
                genBefore.TotalFloor))
            {
                GD.Print($"[Sts2AiAutoPlay] Ignored transient action exception during SL/reload: {ex.Message}");
            }
            else
            {
                GD.PrintErr($"[Sts2AiAutoPlay] SpireNet action {actionIndex} threw: {ex.Message}");
                HandleSpireNetFailure(ex.Message);
            }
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
                SaveLoadTracker.RecordAutoPause((int)_mode);
                _mode = AiModMode.Advisor;
            }
            _pauseBanner = HudLocalization.Current.StatusAutoPaused(MaxConsecutiveFailures, message);
            GD.PrintErr($"[Sts2AiAutoPlay] {_pauseBanner}");
        }
    }

    private static Player? ResolveLocalPlayer(RunState runState)
    {
        if (LocalContext.NetId.HasValue)
        {
            Player? me = runState.GetPlayer(LocalContext.NetId.Value);
            if (me != null)
            {
                return me;
            }
        }
        return runState.Players.FirstOrDefault();
    }

    private static bool TryAdvanceNonDecisionUi()
    {
        Node? root = (Engine.GetMainLoop() as SceneTree)?.Root;
        Node? eventRoom = root?.GetNodeOrNull("/root/Game/RootSceneContainer/Run/RoomContainer/EventRoom");
        if (eventRoom == null || !GodotObject.IsInstanceValid(eventRoom))
        {
            return false;
        }

        NAncientEventLayout? ancientLayout = FindFirstNode<NAncientEventLayout>(eventRoom);
        if (ancientLayout == null || !GodotObject.IsInstanceValid(ancientLayout))
        {
            return false;
        }

        var buttons = new List<NEventOptionButton>();
        FindAllNodes(ancientLayout, buttons);
        foreach (NEventOptionButton btn in buttons)
        {
            if (btn.IsVisibleInTree() && btn.IsEnabled && !btn.Option.IsLocked)
            {
                return false;
            }
        }

        NButton? dialogueHitbox = ancientLayout.GetNodeOrNull<NButton>("%DialogueHitbox");
        if (dialogueHitbox != null && dialogueHitbox.Visible && dialogueHitbox.IsEnabled)
        {
            dialogueHitbox.EmitSignal(NClickableControl.SignalName.Released, dialogueHitbox);
            return true;
        }

        return false;
    }

    private static T? FindFirstNode<T>(Node? start) where T : Node
    {
        if (start == null || !GodotObject.IsInstanceValid(start))
        {
            return null;
        }
        if (start is T result)
        {
            return result;
        }
        foreach (Node child in start.GetChildren())
        {
            T? found = FindFirstNode<T>(child);
            if (found != null)
            {
                return found;
            }
        }
        return null;
    }

    private static void FindAllNodes<T>(Node node, List<T> found) where T : Node
    {
        if (!GodotObject.IsInstanceValid(node))
        {
            return;
        }
        if (node is T item)
        {
            found.Add(item);
        }
        foreach (Node child in node.GetChildren())
        {
            FindAllNodes(child, found);
        }
    }
}
