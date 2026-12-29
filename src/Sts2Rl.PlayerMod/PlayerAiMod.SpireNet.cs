using System;
using System.Collections.Generic;
using System.Diagnostics;
using System.Linq;
using System.Threading.Tasks;
using Godot;
using HarmonyLib;
using MegaCrit.Sts2.Core.Combat;
using MegaCrit.Sts2.Core.Context;
using MegaCrit.Sts2.Core.Entities.CardRewardAlternatives;
using MegaCrit.Sts2.Core.Entities.Cards;
using MegaCrit.Sts2.Core.Entities.Creatures;
using MegaCrit.Sts2.Core.Entities.Merchant;
using MegaCrit.Sts2.Core.Entities.Players;
using MegaCrit.Sts2.Core.Hooks;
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
using SpireHost.Driver.Combat;
using SpireHost.Obs.Schema;
using Sts2Rl.Inference;
using Sts2Rl.Inference.SpireNet;
using Sts2Rl.SpireObs;

namespace Sts2AiAutoPlay;

public static partial class PlayerAiMod
{
    private sealed class SkippedCardRewardEntry
    {
        public List<CardCreationResult> SeenOptions { get; init; } = new();
        public List<CardRewardAlternative> SeenAlternatives { get; init; } = new();
        public Dictionary<string, int> MutatingRelics { get; init; } = new(StringComparer.OrdinalIgnoreCase);
        public string CheckedStateSig { get; set; } = string.Empty;
        public bool Unblocked { get; set; }
    }

    private static readonly SpireNetCycleGuard SpireCycleGuard = new();
    private static readonly SpireNetPredictionCache SpirePredictionCache = new();
    private static readonly CoopYieldGuard CoopYield = new();
    private static readonly ShopPotionPurchaseTracker ShopPotionTracker = new();
    private static readonly Dictionary<CardReward, SkippedCardRewardEntry> SkippedCardRewards = new();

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
    private static bool _hasIdleCombatFp;
    private static ulong _idleCombatFp;
    private static bool _idleCombatYielding;
    private static long _idleCombatLastYieldRefreshMs;
    private static RewardsSet? _trackedRewardsSet;
    private static CardReward? _lastViewedCardReward;
    private static List<CardCreationResult>? _lastViewedCardRewardOptions;
    private static List<CardRewardAlternative>? _lastViewedCardRewardAlts;

    private static void InitSpireNetSubsystem(ModStorage storage)
    {
        try
        {
            string? spireVocabJson = storage.ReadModFolderText(SharedModContract.VocabAssetPath);
            if (string.IsNullOrWhiteSpace(spireVocabJson))
            {
                return;
            }

            string? engLocJson = storage.ReadModFolderText(SharedModContract.EnglishLocalizationAssetPath);

            // Resolve catalog hash from any bundled .snm header without eagerly unpacking a full model on startup.
            int catalogHash = SharedModContract.DefaultCatalogHash;
            int initialResetFlags = FrameSource.ResetFlags;
            if (TryPeekAnyBundledSnmHeader(storage, out int headerCatalogHash, out int headerResetFlags))
            {
                catalogHash = headerCatalogHash;
                initialResetFlags = headerResetFlags;
            }

            if (!_spireHooksInstalled)
            {
                SpireAdvisor.SpireObsBridge.RegisterRunContextProvider(ModId, () => _spireScanner?.Context);
                SpireAdvisor.SpireObsBridge.EnsureObsHooksInstalled(SharedModContract.SharedObsHarmonyId);
                _spireHooksInstalled = true;
            }

            _spireFrameSource = new FrameSource(spireVocabJson, catalogHash, engLocJson, initialResetFlags);
            _spireScanner = new Scanner(_spireFrameSource);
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

    private static readonly string?[] KnownModelProbeKeys =
        { "IRONCLAD", "SILENT", "DEFECT", "REGENT", "NECROBINDER", "FOOL", null };

    private static bool TryResolveAnySnm(ModStorage storage, out string relPath, out bool fromUserData)
    {
        foreach (string? key in KnownModelProbeKeys)
        {
            (string? userPath, _) = CharacterModelResolver.ResolveSnm(name => storage.Exists(name), key);
            if (!string.IsNullOrEmpty(userPath))
            {
                relPath = userPath;
                fromUserData = true;
                return true;
            }
            (string? modPath, _) = CharacterModelResolver.ResolveSnm(name => storage.ModFolderFileExists(name), key);
            if (!string.IsNullOrEmpty(modPath))
            {
                relPath = modPath;
                fromUserData = false;
                return true;
            }
        }
        (string? userCoop, _) = CharacterModelResolver.ResolveCoopSnm(name => storage.Exists(name), null);
        if (!string.IsNullOrEmpty(userCoop))
        {
            relPath = userCoop;
            fromUserData = true;
            return true;
        }
        (string? modCoop, _) = CharacterModelResolver.ResolveCoopSnm(name => storage.ModFolderFileExists(name), null);
        if (!string.IsNullOrEmpty(modCoop))
        {
            relPath = modCoop;
            fromUserData = false;
            return true;
        }
        relPath = string.Empty;
        fromUserData = false;
        return false;
    }

    private static bool TryPeekAnyBundledSnmHeader(ModStorage storage, out int catalogHash, out int resetFlags)
    {
        catalogHash = 0;
        resetFlags = FrameSource.ResetFlags;
        if (!TryResolveAnySnm(storage, out string relPath, out bool fromUserData))
        {
            return false;
        }
        byte[]? bytes = fromUserData ? storage.ReadBytes(relPath) : storage.ReadModFolderBytes(relPath);
        if (bytes == null || !SharedSnmModelCache.TryPeekHeader(bytes, out SnmHeaderInfo header))
        {
            return false;
        }
        catalogHash = header.CatalogHash;
        if (header.ResetFlags != 0)
        {
            resetFlags = header.ResetFlags;
        }
        return true;
    }

    private static bool HasAnySpireNetModel(ModStorage storage)
    {
        if (TryResolveAnySnm(storage, out _, out _))
        {
            return true;
        }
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

        string cacheKey = SharedSnmModelCache.MakeKey(ModId, fromUserData, relPath);
        if (_activeSnm != null && string.Equals(_activeSnmKey, cacheKey, StringComparison.OrdinalIgnoreCase))
        {
            return true;
        }

        long nowMs = Stopwatch.GetTimestamp() * 1000L / Stopwatch.Frequency;
        SnmLoadState state = SharedSnmModelCache.TryGetOrStartLoad(
            cacheKey,
            () => fromUserData ? storage.ReadBytes(relPath) : storage.ReadModFolderBytes(relPath),
            out SpireNetModel? cached,
            out string loadErr,
            wait: wait,
            nowMs: nowMs);
        if (state == SnmLoadState.Pending)
        {
            return false;
        }
        if (state != SnmLoadState.Ready || cached == null)
        {
            _snmLoadError = $"Failed loading SpireNet {displayName}: {loadErr}";
            GD.PrintErr($"[Sts2AiAutoPlay] {_snmLoadError}");
            return false;
        }

        _activeSnm = cached;
        _activeSnmKey = cacheKey;
        _activeSnmTag = $"SpireNet:{displayName}";
        _spireFrameSource?.SetResetFlags(cached.ResetFlags);
        GD.Print($"[Sts2AiAutoPlay] Active SpireNet model -> {displayName} (char={characterKey ?? "default"}, d={cached.DModel}, layers={cached.NLayers}, rf={cached.ResetFlags})");
        return true;
    }

    private static void ResetSpireNetRunState()
    {
        _spireStepId = 0;
        _unsupportedRouteKey = string.Empty;
        _lastSpireDispatchedHash = 0;
        _lastSpireDispatchedAction = -1;
        _lastSpireDispatchedAtMs = 0;
        _hasIdleCombatFp = false;
        _idleCombatFp = 0;
        _idleCombatYielding = false;
        _idleCombatLastYieldRefreshMs = 0;
        _trackedRewardsSet = null;
        _lastViewedCardReward = null;
        _lastViewedCardRewardOptions = null;
        _lastViewedCardRewardAlts = null;
        SkippedCardRewards.Clear();
        SpireCycleGuard.Reset();
        ShopPotionTracker.Reset();
        Neutral.Reset();
        CoopYield.Reset();
        Assist.CurrentSelection = null;
        _overlay?.ResetEvaluation();
    }

    private static string ComputeRewardRecheckSignature(Player player)
    {
        var relicPart = string.Join(",", player.Relics.Select(r => $"{r.Id.Entry}:{r.DisplayAmount}"));
        var deckPart = string.Join(",", player.Deck.Cards.Select(DeckWhatIf.KeyOf));
        return relicPart + "|" + deckPart;
    }

    private static List<string> CollectOwnedRelicIds(Player player)
    {
        var ids = new List<string>(player.Relics.Count);
        for (int i = 0; i < player.Relics.Count; i++)
        {
            ids.Add(player.Relics[i].Id.Entry);
        }
        return ids;
    }

    private static void RecordSkippedCardReward(CardReward reward, Player localPlayer)
    {
        List<string> ownedRelics = CollectOwnedRelicIds(localPlayer);
        SkippedCardRewards[reward] = new SkippedCardRewardEntry
        {
            SeenOptions = ReferenceEquals(reward, _lastViewedCardReward) && _lastViewedCardRewardOptions != null
                ? new List<CardCreationResult>(_lastViewedCardRewardOptions)
                : new List<CardCreationResult>(),
            SeenAlternatives = ReferenceEquals(reward, _lastViewedCardReward) && _lastViewedCardRewardAlts != null
                ? new List<CardRewardAlternative>(_lastViewedCardRewardAlts)
                : new List<CardRewardAlternative>(),
            MutatingRelics = UxGuardRules.CountMutatingRelics(ownedRelics),
            CheckedStateSig = ComputeRewardRecheckSignature(localPlayer),
            Unblocked = false,
        };
    }

    private static bool PreInferSkippedCardRewardWantsSkip(
        CardReward reward,
        SkippedCardRewardEntry entry,
        Decision rewardDecision,
        int localSeat)
    {
        if (_spireFrameSource == null || _activeSnm == null || _spireScanner == null
            || rewardDecision.Episode == null
            || entry.SeenOptions.Count == 0
            || entry.SeenAlternatives.Count == 0)
        {
            return false;
        }
        try
        {
            Decision preDecision = SpireAdvisor.SpireObsBridge.BuildCardRewardPreInferDecision(
                reward, entry.SeenOptions, entry.SeenAlternatives, rewardDecision.Episode, localSeat);
            if (preDecision.Actions.Count == 0)
            {
                return false;
            }
            byte[] preBytes = _spireFrameSource.Encode(preDecision, _spireScanner.Episode, _spireStepId, 0);
            List<int> preBlacklist = SpireUxBanHelper.CollectBlacklistBans(
                preDecision,
                localSeat,
                inCombat: false,
                SharedAcquisitionBlacklist.Current);
            int[] preBans = SpireNetCycleGuard.FilterExtraBans(preBlacklist, preDecision.Actions.Count);
            SpireNetPrediction prePred = _activeSnm.Predict(SpireNetFrame.Parse(preBytes), preBans);
            if (prePred.BestAction < 0 || prePred.BestAction >= preDecision.Actions.Count)
            {
                return false;
            }
            LegalAction best = preDecision.Actions[prePred.BestAction];
            return best.Source.Kind == RefKind.CardRewardAlt
                && string.Equals(best.Source.CardRewardAlt.OptionId, "Skip", StringComparison.OrdinalIgnoreCase);
        }
        catch
        {
            return false;
        }
    }

    private static void TrackCardRewardSkipState(Decision decision, Player localPlayer, int localSeat)
    {
        if (decision.Kind == DecisionKind.CardReward && decision.Context is CardRewardContext crc)
        {
            _lastViewedCardReward = crc.Reward;
            _lastViewedCardRewardOptions = crc.Options.ToList();
            _lastViewedCardRewardAlts = crc.Alternatives.ToList();
            return;
        }

        if (decision.Kind == DecisionKind.Reward && decision.Context is RewardContext rc)
        {
            if (!ReferenceEquals(rc.Set, _trackedRewardsSet))
            {
                _trackedRewardsSet = rc.Set;
                SkippedCardRewards.Clear();
                _lastViewedCardReward = null;
                _lastViewedCardRewardOptions = null;
                _lastViewedCardRewardAlts = null;
            }
            else
            {
                // Returned from a CardReward screen to the same RewardsSet without picking a card -> mark skipped.
                if (_lastViewedCardReward != null)
                {
                    if (!_lastViewedCardReward.SuccessfullySelected
                        && rc.Set.Rewards.Contains(_lastViewedCardReward))
                    {
                        RecordSkippedCardReward(_lastViewedCardReward, localPlayer);
                    }
                    _lastViewedCardReward = null;
                    _lastViewedCardRewardOptions = null;
                    _lastViewedCardRewardAlts = null;
                }

                // If player acquired a relic or modified the deck on this same RewardsSet, re-check skipped CardRewards:
                // mutating relics (Egg/Lens/Glitter/etc.) unblock immediately; non-mutating relics run 1-step pre-inference
                // on the already-seen offers so the screen is never re-opened pointlessly if the model still skips.
                if (SkippedCardRewards.Count > 0)
                {
                    string curSig = ComputeRewardRecheckSignature(localPlayer);
                    Dictionary<string, int> curMutating = UxGuardRules.CountMutatingRelics(CollectOwnedRelicIds(localPlayer));
                    List<CardReward>? toRemove = null;
                    foreach (var kv in SkippedCardRewards)
                    {
                        CardReward cr = kv.Key;
                        SkippedCardRewardEntry entry = kv.Value;
                        if (cr.SuccessfullySelected || !rc.Set.Rewards.Contains(cr))
                        {
                            toRemove ??= new List<CardReward>();
                            toRemove.Add(cr);
                            continue;
                        }
                        if (entry.Unblocked || string.Equals(entry.CheckedStateSig, curSig, StringComparison.Ordinal))
                        {
                            continue;
                        }
                        if (UxGuardRules.HasNewMutatingRelic(entry.MutatingRelics, curMutating))
                        {
                            toRemove ??= new List<CardReward>();
                            toRemove.Add(cr);
                            continue;
                        }
                        entry.CheckedStateSig = curSig;
                        if (!PreInferSkippedCardRewardWantsSkip(cr, entry, decision, localSeat))
                        {
                            entry.Unblocked = true;
                        }
                    }
                    if (toRemove != null)
                    {
                        for (int i = 0; i < toRemove.Count; i++)
                        {
                            SkippedCardRewards.Remove(toRemove[i]);
                        }
                    }
                }
            }
            return;
        }

        if (decision.Kind != DecisionKind.Map)
        {
            _lastViewedCardReward = null;
            _lastViewedCardRewardOptions = null;
            _lastViewedCardRewardAlts = null;
        }
    }

    private static PotionDiscardScene ToPotionDiscardScene(DecisionKind kind) => kind switch
    {
        DecisionKind.Combat => PotionDiscardScene.Combat,
        DecisionKind.Map => PotionDiscardScene.Map,
        DecisionKind.Rest => PotionDiscardScene.Rest,
        DecisionKind.Reward => PotionDiscardScene.Reward,
        DecisionKind.Shop => PotionDiscardScene.Shop,
        DecisionKind.Event => PotionDiscardScene.Event,
        _ => PotionDiscardScene.Other,
    };

    private static Dictionary<int, string> SnapshotOwnedPotions(Player player)
    {
        var owned = new Dictionary<int, string>();
        IReadOnlyList<PotionModel?> slots = player.PotionSlots;
        for (int i = 0; i < slots.Count; i++)
        {
            if (slots[i] is { } p && !p.HasBeenRemovedFromState)
            {
                owned[i] = p.Id.Entry;
            }
        }
        return owned;
    }

    private static bool HasUnclaimedProcurablePotionReward(Decision decision, RunState run, Player localPlayer)
    {
        if (decision.Context is not RewardContext rc || rc.Set == null)
        {
            return false;
        }
        List<Reward> rewards = rc.Set.Rewards;
        for (int i = 0; i < rewards.Count; i++)
        {
            Reward r = rewards[i];
            if (r.SuccessfullySelected || r is LinkedRewardSet || r.ParentRewardSet != null)
            {
                continue;
            }
            if (r is PotionReward { Potion: { } potion }
                && Hook.ShouldProcurePotion(run, localPlayer.Creature.CombatState, potion, localPlayer))
            {
                return true;
            }
        }
        return false;
    }

    private static bool ShopHasAffordableProcurablePotion(Decision decision, RunState run, Player localPlayer)
    {
        if (decision.Context is not ShopContext sc || sc.Inventory == null)
        {
            return false;
        }
        List<MerchantEntry> entries = sc.Inventory.AllEntries;
        for (int i = 0; i < entries.Count; i++)
        {
            if (entries[i] is MerchantPotionEntry { IsStocked: true, EnoughGold: true, Model: { } potion }
                && Hook.ShouldProcurePotion(run, localPlayer.Creature.CombatState, potion, localPlayer))
            {
                return true;
            }
        }
        return false;
    }

    private static bool EventHasPotionOption(Decision decision, int localSeat)
    {
        if (decision.Context is not EventContext ec || ec.Finished)
        {
            return false;
        }
        var clickableOptionIndices = new HashSet<int>();
        for (int i = 0; i < decision.Actions.Count; i++)
        {
            LegalAction a = decision.Actions[i];
            if (a.Seat == localSeat && a.Verb == Verb.ChooseOption && a.Source.Kind == RefKind.EventOption)
            {
                clickableOptionIndices.Add(a.Source.Index);
            }
        }
        for (int k = 0; k < ec.Options.Count; k++)
        {
            EventOptionInfo opt = ec.Options[k];
            if (opt.Synthesized || opt.Index < 0 || opt.IsLocked || opt.IsProceed)
            {
                continue;
            }
            if (clickableOptionIndices.Count > 0 && !clickableOptionIndices.Contains(opt.Index))
            {
                continue;
            }
            if (!string.IsNullOrEmpty(opt.TextKey) && PotionDiscardGuard.EventPotionOptionKeys.Contains(opt.TextKey))
            {
                return true;
            }
            if (opt.Relic != null && PotionDiscardGuard.PotionGrantingRelics.Contains(opt.Relic.Id.Entry))
            {
                return true;
            }
            for (int m = 0; m < opt.Models.Count; m++)
            {
                if (opt.Models[m] is RelicModel rm && PotionDiscardGuard.PotionGrantingRelics.Contains(rm.Id.Entry))
                {
                    return true;
                }
            }
        }
        return false;
    }

    private static List<int> BuildSpireNetExtraBans(Decision decision, RunState run, Player localPlayer, int localSeat)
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
                    && SkippedCardRewards.TryGetValue(cr, out SkippedCardRewardEntry? skipEntry)
                    && !skipEntry.Unblocked)
                {
                    bans.Add(i);
                }
            }
        }

        // 1b. User-configured card/relic acquisition blacklist (respects Scope and falls back when all options are banned).
        bool inCombat = CombatManager.Instance?.IsInProgress == true;
        List<int> blacklistBans = SpireUxBanHelper.CollectBlacklistBans(
            decision,
            localSeat,
            inCombat,
            SharedAcquisitionBlacklist.Current);
        for (int i = 0; i < blacklistBans.Count; i++)
        {
            if (!bans.Contains(blacklistBans[i]))
            {
                bans.Add(blacklistBans[i]);
            }
        }

        if (!GuardOptions.Enabled)
        {
            return bans;
        }

        var ownedRelics = new List<string>(localPlayer.Relics.Count);
        for (int r = 0; r < localPlayer.Relics.Count; r++)
        {
            ownedRelics.Add(localPlayer.Relics[r].Id.Entry);
        }

        // 2. On Reward screen: claim BOWLER_HAT / DRAGON_FRUIT before Gold (unless ECTOPLASM),
        //    and claim Gold / Relic before opening CardReward / SpecialCardReward.
        if (decision.Kind == DecisionKind.Reward)
        {
            var rewardInfos = new List<RewardActionInfo>(n);
            for (int i = 0; i < n; i++)
            {
                if (blacklistBans.Contains(i))
                {
                    // Never let a blacklisted RelicReward block claiming Gold or CardReward.
                    continue;
                }
                LegalAction a = decision.Actions[i];
                if (a.Seat != localSeat || a.Verb != Verb.ChooseOption || a.Source.Kind != RefKind.Reward)
                {
                    continue;
                }
                RewardActionKind rk = a.Source.Reward switch
                {
                    GoldReward => RewardActionKind.Gold,
                    RelicReward => RewardActionKind.Relic,
                    CardReward => RewardActionKind.Card,
                    SpecialCardReward => RewardActionKind.SpecialCard,
                    _ => RewardActionKind.Other,
                };
                string relicId = a.Source.Reward is RelicReward { Relic: { } rel } ? rel.Id.Entry : string.Empty;
                rewardInfos.Add(new RewardActionInfo(i, rk, relicId));
            }
            List<int> rewardBans = UxGuardRules.GetRewardOrderingBans(rewardInfos, ownedRelics, GuardOptions.PrioritizeFreeRewards);
            for (int i = 0; i < rewardBans.Count; i++)
            {
                if (!bans.Contains(rewardBans[i]))
                {
                    bans.Add(rewardBans[i]);
                }
            }
        }

        // 2b. On Event screen: avoid unsafe options (e.g., Trial.DoubleDown abandon-run loop).
        if (decision.Kind == DecisionKind.Event)
        {
            var eventOpts = new List<EventOptionActionInfo>(n);
            for (int i = 0; i < n; i++)
            {
                LegalAction a = decision.Actions[i];
                if (a.Seat == localSeat && a.Verb == Verb.ChooseOption && a.Source.Kind == RefKind.EventOption)
                {
                    eventOpts.Add(new EventOptionActionInfo(i, a.Source.EventOption.TextKey));
                }
            }
            List<int> unsafeEventBans = UxGuardRules.GetUnsafeEventOptionBans(eventOpts);
            for (int i = 0; i < unsafeEventBans.Count; i++)
            {
                if (!bans.Contains(unsafeEventBans[i]))
                {
                    bans.Add(unsafeEventBans[i]);
                }
            }
        }

        // 3. Block pointless DiscardPotion (aligned with SpireAdvisor v1.9.0 ux_guard.py / cycle.py).
        if (GuardOptions.BlockPointlessPotionDiscard)
        {
            var discardActions = new List<PotionSlotAction>();
            var useActions = new List<PotionSlotAction>();
            IReadOnlyList<PotionModel?> slots = localPlayer.PotionSlots;
            for (int i = 0; i < n; i++)
            {
                LegalAction a = decision.Actions[i];
                if (a.Seat != localSeat || a.Source.Kind != RefKind.PotionSlot)
                {
                    continue;
                }
                int slotIdx = a.Source.Index;
                string pid = slotIdx >= 0 && slotIdx < slots.Count && slots[slotIdx] != null
                    ? slots[slotIdx]!.Id.Entry
                    : string.Empty;
                if (a.Verb == Verb.DiscardPotion)
                {
                    discardActions.Add(new PotionSlotAction(i, slotIdx, pid));
                }
                else if (a.Verb == Verb.UsePotion)
                {
                    useActions.Add(new PotionSlotAction(i, slotIdx, pid));
                }
            }

            if (discardActions.Count > 0)
            {
                PotionDiscardScene scene = ToPotionDiscardScene(decision.Kind);
                EventContext? evCtx = decision.Kind == DecisionKind.Event ? decision.Context as EventContext : null;
                var ctx = new PotionDiscardContext
                {
                    Scene = scene,
                    BeltFull = localPlayer.MaxPotionCount > 0 && !localPlayer.HasOpenPotionSlots,
                    OwnedRelicIds = ownedRelics,
                    HasUnclaimedProcurablePotionReward = decision.Kind == DecisionKind.Reward
                        && HasUnclaimedProcurablePotionReward(decision, run, localPlayer),
                    ShopHasAffordableProcurablePotion = decision.Kind == DecisionKind.Shop
                        && ShopHasAffordableProcurablePotion(decision, run, localPlayer),
                    ShopBoughtSlots = decision.Kind == DecisionKind.Shop ? ShopPotionTracker.BoughtSlots : null,
                    EventId = evCtx?.EventId,
                    EventIsFinished = evCtx?.Finished ?? false,
                    EventHasPotionOption = decision.Kind == DecisionKind.Event && EventHasPotionOption(decision, localSeat),
                    DiscardActions = discardActions,
                    UseActions = useActions,
                };

                List<int> discardBans = PotionDiscardGuard.GetBannedActionIndices(ctx);
                for (int i = 0; i < discardBans.Count; i++)
                {
                    if (!bans.Contains(discardBans[i]))
                    {
                        bans.Add(discardBans[i]);
                    }
                }
            }
        }

        // 4. CardSelect guardrails: prevent Cancel loop on DeckUpgrade/DeckEnchant and avoid duplicating Curses on Dolly's Mirror.
        if (decision.Kind == DecisionKind.CardSelect && decision.Context is CardSelectContext csc)
        {
            if (csc.Kind is CardSelectKind.DeckUpgrade or CardSelectKind.DeckEnchant)
            {
                for (int i = 0; i < n; i++)
                {
                    if (decision.Actions[i].Verb == Verb.Cancel && !bans.Contains(i))
                    {
                        bans.Add(i);
                    }
                }
            }

            string promptFullKey = string.IsNullOrEmpty(csc.PromptKey)
                ? string.Empty
                : $"{csc.PromptTable}/{csc.PromptKey}";
            if (string.Equals(promptFullKey, UxGuardRules.DollysMirrorPromptKey, StringComparison.Ordinal))
            {
                var candidates = new List<CardSelectCandidateInfo>(n);
                for (int i = 0; i < n; i++)
                {
                    LegalAction a = decision.Actions[i];
                    if (a.Seat == localSeat && a.Verb == Verb.SelectCard && a.Source.Object is CardModel cm)
                    {
                        candidates.Add(new CardSelectCandidateInfo(i, cm.Type == CardType.Curse));
                    }
                }
                List<int> curseBans = UxGuardRules.GetDollysMirrorCurseBans(promptFullKey, candidates);
                for (int i = 0; i < curseBans.Count; i++)
                {
                    if (!bans.Contains(curseBans[i]))
                    {
                        bans.Add(curseBans[i]);
                    }
                }
            }

            if (string.Equals(promptFullKey, UxGuardRules.GamblingChipPromptKey, StringComparison.Ordinal))
            {
                bool hasConfirm = false;
                var chipCandidates = new List<FiddleChipCandidateInfo>(n);
                for (int i = 0; i < n; i++)
                {
                    LegalAction a = decision.Actions[i];
                    if (a.Seat != localSeat)
                    {
                        continue;
                    }
                    if (a.Verb == Verb.ConfirmSelection)
                    {
                        hasConfirm = true;
                    }
                    else if (a.Verb == Verb.SelectCard && a.Source.Object is CardModel cm)
                    {
                        bool hasSly = SpireAdvisor.SpireObsBridge.CardHasSly(cm);
                        chipCandidates.Add(new FiddleChipCandidateInfo(i, cm.Id.Entry, hasSly));
                    }
                }
                List<int> chipBans = UxGuardRules.GetFiddleGamblingChipBans(promptFullKey, ownedRelics, hasConfirm, chipCandidates);
                for (int i = 0; i < chipBans.Count; i++)
                {
                    if (!bans.Contains(chipBans[i]))
                    {
                        bans.Add(chipBans[i]);
                    }
                }
            }
        }

        return bans;
    }

    private static SpireNetPrediction TryApplySafePoisonLethalOverride(
        Decision decision,
        SpireNetFrame parsedFrame,
        RunState run,
        int localSeat,
        SpireNetPrediction pred)
    {
        if (!GuardOptions.Enabled
            || decision.Kind != DecisionKind.Combat
            || decision.Context is not CombatContext cc
            || pred.BestAction < 0
            || pred.BestAction >= decision.Actions.Count)
        {
            return pred;
        }

        LegalAction chosen = decision.Actions[pred.BestAction];
        if (chosen.Seat != localSeat || chosen.Verb is not (Verb.PlayCard or Verb.DiscardPotion))
        {
            return pred;
        }

        int endTurnIdx = -1;
        for (int i = 0; i < decision.Actions.Count; i++)
        {
            LegalAction a = decision.Actions[i];
            if (a.Seat == localSeat && a.Verb == Verb.EndTurn)
            {
                endTurnIdx = i;
                break;
            }
        }
        if (endTurnIdx < 0 || endTurnIdx == pred.BestAction)
        {
            return pred;
        }

        int nCre = parsedFrame.RowCounts[SpireNetSchema.TCreatures];
        var enemies = new List<EnemyPoisonSnapshot>(nCre);
        for (int r = 0; r < nCre; r++)
        {
            int kind = parsedFrame.GetCell(SpireNetSchema.TCreatures, r, CreatureC.Kind);
            if (kind == SpireNetSchema.CreatureKindEnemy)
            {
                bool alive = parsedFrame.GetCell(SpireNetSchema.TCreatures, r, CreatureC.Alive) != 0;
                int hp = parsedFrame.GetCell(SpireNetSchema.TCreatures, r, CreatureC.Hp);
                int poisonNext = parsedFrame.GetCell(SpireNetSchema.TCreatures, r, CreatureC.PoisonNextTurn);
                enemies.Add(new EnemyPoisonSnapshot(alive, hp, poisonNext));
            }
        }

        var enemyPowers = new List<string>();
        var playerPowers = new List<string>();
        for (int i = 0; i < cc.Creatures.Count; i++)
        {
            Creature c = cc.Creatures[i];
            if (i >= cc.AllyCount)
            {
                for (int p = 0; p < c.Powers.Count; p++)
                {
                    enemyPowers.Add(c.Powers[p].Id.Entry);
                }
            }
            else if (c.IsPlayer && c.IsAlive)
            {
                for (int p = 0; p < c.Powers.Count; p++)
                {
                    playerPowers.Add(c.Powers[p].Id.Entry);
                }
            }
        }

        var playerRelics = new List<string>();
        var handCards = new List<string>();
        var drawCards = new List<string>();
        for (int s = 0; s < run.Players.Count; s++)
        {
            Player p = run.Players[s];
            for (int r = 0; r < p.Relics.Count; r++)
            {
                playerRelics.Add(p.Relics[r].Id.Entry);
            }
            if (p.Creature.IsAlive && p.PlayerCombatState is { } pcs)
            {
                IReadOnlyList<CardModel> hand = pcs.Hand.Cards;
                for (int h = 0; h < hand.Count; h++)
                {
                    handCards.Add(hand[h].Id.Entry);
                }
                IReadOnlyList<CardModel> draw = pcs.DrawPile.Cards;
                for (int dr = 0; dr < draw.Count; dr++)
                {
                    drawCards.Add(draw[dr].Id.Entry);
                }
            }
        }

        var ctx = new PoisonLethalContext
        {
            EndTurnActionIndex = endTurnIdx,
            Enemies = enemies,
            AllEnemyPowerIds = enemyPowers,
            AlivePlayerPowerIds = playerPowers,
            PlayerRelicIds = playerRelics,
            HandCardIds = handCards,
            DrawCardIds = drawCards,
        };
        return UxGuardRules.IsSafePoisonLethal(ctx)
            ? UxGuardRules.ApplyPoisonLethalOverride(pred, endTurnIdx)
            : pred;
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

        bool enableCoopYieldScan = isMultiplayer && GuardOptions.Enabled;
        CombatManager? activeCm = CombatManager.Instance;
        RunManager? activeRm = RunManager.Instance;
        CombatState? activeCs = null;
        bool inQuiescentCombat = activeCm != null
            && activeRm != null
            && activeCm.IsInProgress
            && CombatReadiness.Engine(activeCm, activeRm, out activeCs) == NotReady.Ready
            && activeCs != null;
        ulong combatFp = 0;
        if (inQuiescentCombat)
        {
            combatFp = ComputeLocalCombatFastKey(activeCm!, activeRm!, run, activeCs!, _spireScanner.Episode, _activeSnm, enableCoopYieldScan);
            long curNowMs = clock.ElapsedMilliseconds;
            bool canFastSkip = _hasIdleCombatFp
                && combatFp == _idleCombatFp
                && !_stepOnceRequested
                && !Neutral.HasPendingWork
                && (_mode == AiModMode.Advisor
                    || SaveLoadTracker.IsInSettleGrace(curNowMs)
                    || actionTimer.Elapsed.TotalSeconds < delaySec
                    || (_idleCombatYielding && curNowMs - _idleCombatLastYieldRefreshMs < 1000));
            if (canFastSkip)
            {
                _overlay?.UpdateHeader(_mode, delaySec, string.Empty);
                return true;
            }
        }
        else
        {
            _hasIdleCombatFp = false;
        }

        ScanResult scan;
        try
        {
            long scanStart = Stopwatch.GetTimestamp();
            scan = _spireScanner.Scan(includeTeammateActions: enableCoopYieldScan);
            TickTimings.Record(TickStage.Scan, scanStart);
        }
        catch (Exception ex)
        {
            _hasIdleCombatFp = false;
            _overlay?.UpdateHeader(_mode, delaySec, string.Empty);
            _overlay?.SetDecisionTransition($"Scan wait: {ex.Message}");
            return true;
        }

        if (scan.State == ScanState.NoRun)
        {
            _hasIdleCombatFp = false;
            return true;
        }

        if (scan.State == ScanState.Busy)
        {
            _hasIdleCombatFp = false;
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
        bool collectForecasts = _overlay == null || _overlay.NeedsWinForecasts;
        NeutralEvaluation.View? neutral = Neutral.Tick(_spireFrameSource, _activeSnm, scan.Decision, run, localPlayer,
            scan.LocalSeat, _spireScanner.Episode, _spireStepId, collectForecasts);

        bool isInCombatDecision = scan.Decision.Kind == DecisionKind.Combat
            || (scan.Decision.Kind == DecisionKind.CardSelect && CombatManager.Instance?.IsInProgress == true);
        bool shouldAutoAct = !scan.Preview &&
            (_mode == AiModMode.AutoFullRun ||
            (_mode == AiModMode.AutoCombat && isInCombatDecision));

        bool isSharedCoopVote = IsCoopSharedVoteDecision(scan.Decision, isMultiplayer);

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
            (string autoBanner, bool autoBannerIsError) = WithModeWarning(run, strings, _pauseBanner, isError: true);
            _overlay?.UpdateHeader(_mode, delaySec, string.Empty);
            _overlay?.UpdateSpireNetRecommendations(
                scan.Decision,
                WithNeutralFigures(autoPred, neutral),
                run.TotalFloor,
                localPlayer.Creature.MaxHp,
                scan.PlayerCount,
                0.0,
                _activeSnmTag,
                autoBanner,
                showFloatingBadges: true,
                alertIsError: autoBannerIsError,
                localSeat: scan.LocalSeat,
                stateKey: neutral?.State ?? 0,
                forecast: neutral?.Forecast,
                preview: scan.Preview);

            long autoNowMs = clock.ElapsedMilliseconds;
            bool waitAfterAutoVote = ActionQueueActivityClassifier.ShouldWaitAfterLocalCoopVote(
                isMultiplayer,
                IsCoopVoteAction(scan.Decision, scan.AutoIndex),
                HasLocalSeatVoted(scan.Decision, scan.LocalSeat),
                manualStepRequested: _stepOnceRequested);
            bool allowAutoStep = shouldAutoAct
                && !waitAfterAutoVote
                && !SaveLoadTracker.IsInSettleGrace(autoNowMs)
                && actionTimer.Elapsed.TotalSeconds >= delaySec;
            if (!scan.Preview && (allowAutoStep || _stepOnceRequested))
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
            _hasIdleCombatFp = false;
            return true;
        }

        // Previews show a state mid-resolution, so nothing that remembers past states sees them.
        if (!scan.Preview)
        {
            TrackCardRewardSkipState(scan.Decision, localPlayer, scan.LocalSeat);
            ShopPotionTracker.Sync(
                ToPotionDiscardScene(scan.Decision.Kind),
                run.TotalFloor,
                localPlayer.Gold,
                SnapshotOwnedPotions(localPlayer));
        }

        byte[] frameBytes;
        long encodeStart = Stopwatch.GetTimestamp();
        try
        {
            frameBytes = _spireFrameSource.Encode(scan.Decision, _spireScanner.Episode, ++_spireStepId, 0);
        }
        catch (Exception ex)
        {
            _overlay?.UpdateHeader(_mode, delaySec, string.Empty);
            if (!scan.Preview)
            {
                _overlay?.SetDecisionTransition($"Encode wait: {ex.Message}");
            }
            return true;
        }

        ulong frameHash = FrameSource.ContentHash(frameBytes);
        SpireNetFrame parsedFrame = SpireNetFrame.Parse(frameBytes);
        SpireNetRoomKey roomKey = SpireNetCycleGuard.ExtractRoomKey(parsedFrame, _spireScanner.Episode);
        List<int> extraBans = BuildSpireNetExtraBans(scan.Decision, run, localPlayer, scan.LocalSeat);
        // Co-op shared vote screens (Map, Shared Event, Treasure Relic) legitimately revisit hashes as
        // teammates change votes while waiting, so never record or ban them in the menu cycle guard.
        int[] bannedActions = (scan.Preview || isSharedCoopVote)
            ? SpireNetCycleGuard.FilterExtraBans(extraBans, parsedFrame.NActions)
            : SpireCycleGuard.Observe(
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

        if (!scan.Preview && (scan.HasTeammateActions || scan.ChoosingTeammateSeat >= 0) && scan.Decision.Kind == DecisionKind.Combat)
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
                yieldEnabled: GuardOptions.Enabled,
                choosingTeammateSeat: scan.ChoosingTeammateSeat);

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

            if (yieldRes.ShouldYield && yieldRes.TeammateSeat >= 0)
            {
                shouldYieldToTeammate = true;
                bool isChoiceWait = yieldRes.TeammateActionIndex < 0;
                if (string.IsNullOrEmpty(bannerText))
                {
                    float remainSec = MathF.Max(0.1f, yieldRes.RemainingWaitMs / 1000f);
                    if (isChoiceWait)
                    {
                        bannerText = strings.StatusTeammateThinking(remainSec);
                    }
                    else
                    {
                        string allyName = FormatTeammateName(run, yieldRes.TeammateSeat);
                        string allyAction = Labels.Of(scan.Decision, yieldRes.TeammateActionIndex);
                        bannerText = strings.StatusWaitingTeammate(allyName, allyAction, remainSec);
                    }
                    bannerIsError = false;
                }
            }
        }
        else if (!scan.Preview && scan.Decision.Kind != DecisionKind.Combat)
        {
            CoopYield.Reset();
        }

        if (!shouldYieldToTeammate)
        {
            displayPred = TryApplySafePoisonLethalOverride(scan.Decision, parsedFrame, run, scan.LocalSeat, displayPred);
        }

        if (unknownCards.Length > 0 && !(bannerIsError && bannerText.Length > 0))
        {
            string warning = strings.WarnUnknownCards(unknownCards);
            bannerText = bannerText.Length > 0 ? $"{bannerText}\n{warning}" : warning;
            bannerIsError = false;
        }
        (bannerText, bannerIsError) = WithModeWarning(run, strings, bannerText, bannerIsError);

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
            forecast: neutral?.Forecast,
            preview: scan.Preview || shouldYieldToTeammate,
            previewAllowsStep: shouldYieldToTeammate && !scan.Preview);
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
        bool waitAfterVote = chosen >= 0 && chosen < scan.Decision.Actions.Count
            && ActionQueueActivityClassifier.ShouldWaitAfterLocalCoopVote(
                isMultiplayer,
                IsCoopVoteAction(scan.Decision, chosen),
                HasLocalSeatVoted(scan.Decision, scan.LocalSeat),
                manualStepRequested: stepNow);
        bool allowAutoDispatch = shouldAutoAct
            && !shouldYieldToTeammate
            && !waitAfterVote
            && !SaveLoadTracker.IsInSettleGrace(nowMs)
            && actionTimer.Elapsed.TotalSeconds >= delaySec
            && !isDup;

        if (chosen >= 0
            && !scan.Preview
            && chosen < scan.Decision.Actions.Count
            && scan.Decision.Actions[chosen].Seat == scan.LocalSeat
            && (stepNow || allowAutoDispatch))
        {
            _hasIdleCombatFp = false;
            _stepOnceRequested = false;
            _pendingManualActionId = -1;
            actionTimer.Restart();
            _lastSpireDispatchedHash = frameHash;
            _lastSpireDispatchedAction = chosen;
            _lastSpireDispatchedAtMs = nowMs;
            if (!isSharedCoopVote)
            {
                SpireCycleGuard.RecordDispatched(frameHash, chosen, parsedFrame.InCombat, parsedFrame.Kind);
            }
            if (scan.Decision.Kind == DecisionKind.Shop
                && scan.Decision.Actions[chosen].Verb == Verb.ChooseOption
                && scan.Decision.Actions[chosen].Source.Kind == RefKind.ShopEntry
                && scan.Decision.Actions[chosen].Source.ShopEntry is MerchantPotionEntry { Model: { } boughtPot })
            {
                ShopPotionTracker.RecordPendingPurchase(SnapshotOwnedPotions(localPlayer), boughtPot.Id.Entry);
            }
            if (scan.Decision.Kind == DecisionKind.CardReward
                && scan.Decision.Context is CardRewardContext skipCtx
                && scan.Decision.Actions[chosen].Source.Kind == RefKind.CardRewardAlt
                && string.Equals(scan.Decision.Actions[chosen].Source.CardRewardAlt.OptionId, "Skip", StringComparison.OrdinalIgnoreCase))
            {
                RecordSkippedCardReward(skipCtx.Reward, localPlayer);
            }
            await ExecuteSpireNetActionAsync(scan.Decision, chosen, scan.LocalSeat, genBefore);
        }
        else if (inQuiescentCombat && !scan.Preview && scan.Decision.Kind == DecisionKind.Combat)
        {
            _hasIdleCombatFp = true;
            _idleCombatFp = combatFp;
            _idleCombatYielding = shouldYieldToTeammate;
            _idleCombatLastYieldRefreshMs = nowMs;
        }
        else
        {
            _hasIdleCombatFp = false;
        }

        return true;
    }

    private static ulong ComputeLocalCombatFastKey(
        CombatManager cm,
        RunManager rm,
        RunState run,
        CombatState cs,
        int episode,
        SpireNetModel model,
        bool enableCoopYield)
    {
        ulong h = CombatStateFingerprint.ComputeCombatState(cm, rm, run, cs);
        h ^= CombatStateFingerprint.ComputeLocalCombatUiOverlayState(rm) * 1099511628211UL;
        h ^= unchecked((uint)episode) * 0x9E3779B97F4A7C15UL;
        h ^= unchecked((uint)System.Runtime.CompilerServices.RuntimeHelpers.GetHashCode(model));
        if (enableCoopYield)
        {
            h ^= 0x517CC1B727220A95UL;
        }
        return h;
    }

    private static bool IsCoopSharedVoteDecision(Decision decision, bool isMultiplayer)
    {
        if (!isMultiplayer)
        {
            return false;
        }
        return decision.Kind switch
        {
            DecisionKind.Map => true,
            DecisionKind.Event => decision.Context is EventContext { IsShared: true, Finished: false },
            DecisionKind.Treasure => decision.Context is TreasureContext { Finished: false, Relics.Count: > 0 },
            _ => false,
        };
    }

    private static bool IsCoopVoteAction(Decision decision, int actionIndex)
    {
        if (actionIndex < 0 || actionIndex >= decision.Actions.Count)
        {
            return false;
        }
        LegalAction a = decision.Actions[actionIndex];
        return decision.Kind switch
        {
            DecisionKind.Map => a.Verb == Verb.Travel && a.Source.Kind == RefKind.MapPoint,
            DecisionKind.Event => a.Verb == Verb.ChooseOption
                && a.Source.Kind == RefKind.EventOption
                && decision.Context is EventContext { IsShared: true, Finished: false },
            DecisionKind.Treasure => a.Verb == Verb.ChooseOption
                && a.Source.Kind == RefKind.TreasureRelic
                && decision.Context is TreasureContext { Finished: false, Relics.Count: > 0 },
            _ => false,
        };
    }

    private static bool HasLocalSeatVoted(Decision decision, int localSeat)
    {
        if (localSeat < 0)
        {
            return false;
        }
        return decision.Kind switch
        {
            DecisionKind.Map => decision.Context is MapContext mc
                && localSeat < mc.SeatVotes.Count
                && mc.SeatVotes[localSeat] != null,
            DecisionKind.Event => decision.Context is EventContext { IsShared: true, Finished: false } ec
                && localSeat < ec.SeatVotes.Count
                && ec.SeatVotes[localSeat] >= 0,
            DecisionKind.Treasure => decision.Context is TreasureContext { Finished: false, Relics.Count: > 0 } tc
                && localSeat < tc.SeatVotes.Count
                && tc.SeatVotes[localSeat] >= 0,
            _ => false,
        };
    }

    private static (string Text, bool IsError) WithModeWarning(RunState run, HudStrings strings, string banner, bool isError)
    {
        // A custom run can report GameMode.Standard.
        bool standard = run.GameMode == GameMode.Standard && !run.IsCustomGame;
        if (standard || (isError && banner.Length > 0))
        {
            return (banner, isError);
        }
        string warning = strings.WarnNonStandardMode;
        return (banner.Length > 0 ? $"{banner}\n{warning}" : warning, false);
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
