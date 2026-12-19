using System;
using System.Collections.Generic;
using System.Linq;
using MegaCrit.Sts2.Core.Combat;
using MegaCrit.Sts2.Core.Entities.Cards;
using MegaCrit.Sts2.Core.Entities.Creatures;
using MegaCrit.Sts2.Core.Entities.Merchant;
using MegaCrit.Sts2.Core.Entities.Players;
using MegaCrit.Sts2.Core.Entities.Potions;
using MegaCrit.Sts2.Core.Entities.Relics;
using MegaCrit.Sts2.Core.Helpers;
using MegaCrit.Sts2.Core.Localization.DynamicVars;
using MegaCrit.Sts2.Core.Map;
using MegaCrit.Sts2.Core.Models;
using MegaCrit.Sts2.Core.Models.Powers;
using MegaCrit.Sts2.Core.MonsterMoves.Intents;
using MegaCrit.Sts2.Core.Rewards;
using MegaCrit.Sts2.Core.Rooms;
using MegaCrit.Sts2.Core.Runs;
using MegaCrit.Sts2.Core.Runs.History;
using SpireHost.Driver;
using Sts2Rl.Contracts.Observation;
using Sts2Rl.Contracts.Vocab;

namespace Sts2Rl.HeadlessHost;

internal sealed class HeadlessProjection
{
    public required ObservationSnapshot Snapshot { get; init; }
    public required bool[] AuthoritativeActionMask { get; init; }
    public required int[] ActionIdToChoiceIndex { get; init; }
    public bool IsDecisionReady { get; init; }
    public bool IsRunOver { get; init; }
    public bool InCombat { get; init; }
    public RunOutcome Outcome { get; init; }
    public int LocalPlayerHp { get; init; }
    public int LocalPlayerMaxHp { get; init; }
    public int LocalPlayerGold { get; init; }
    public int TotalFloor { get; init; }
    public int AliveEnemies { get; init; }
    public int TotalEnemyHp { get; init; }
    public int DeckSize { get; init; }
    public int UpgradedCardCount { get; init; }
    public int RelicCount { get; init; }
    public int PotionCount { get; init; }
    public bool HasUnclaimedFreeReward { get; init; }
}

/// <summary>
/// Pure model-layer strict-POMDP projector bridging SpireHost.Driver decisions into
/// Sts2Rl.Contracts v3 ObservationSnapshots and authoritative 539-action masks.
/// </summary>
internal sealed class HeadlessProjector
{
    private readonly VocabTable _vocab;
    private readonly HashSet<CardReward> _skippedCardRewards = new();
    private readonly HashSet<ushort> _relicBeforeCardIds = new();
    private readonly HashSet<ushort> _relicBeforeGoldIds = new();
    private readonly ushort _ectoplasmRelicId;
    private int _histAct = -1;
    private int _histFloor = -1;
    private ushort _histRoomSteps;
    private ushort _histLastAction;
    private ScreenKind _parentScreenKind = ScreenKind.Combat;
    private readonly List<ushort> _parentItemIds = new();

    private static readonly string[] RelicBeforeCardNames =
    {
        "BOOK_OF_FIVE_RINGS",
        "LUCKY_FYSH",
        "MOLTEN_EGG",
        "TOXIC_EGG",
        "FROZEN_EGG",
        "FRESNEL_LENS",
    };

    private static readonly string[] RelicBeforeGoldNames =
    {
        "BOWLER_HAT",
        "DRAGON_FRUIT",
    };

    public HeadlessProjector(VocabTable vocab)
    {
        _vocab = vocab ?? throw new ArgumentNullException(nameof(vocab));
        foreach (string entry in RelicBeforeCardNames)
        {
            ushort id = _vocab.GetModelId("RELIC", entry);
            if (id > VocabTable.UnknownId) _relicBeforeCardIds.Add(id);
        }
        foreach (string entry in RelicBeforeGoldNames)
        {
            ushort id = _vocab.GetModelId("RELIC", entry);
            if (id > VocabTable.UnknownId) _relicBeforeGoldIds.Add(id);
        }
        ushort ecto = _vocab.GetModelId("RELIC", "ECTOPLASM");
        _ectoplasmRelicId = ecto > VocabTable.UnknownId ? ecto : (ushort)0;
    }

    public void ResetEpisodeTracking()
    {
        _skippedCardRewards.Clear();
        _histAct = -1;
        _histFloor = -1;
        _histRoomSteps = 0;
        _histLastAction = 0;
        _parentScreenKind = ScreenKind.Combat;
        _parentItemIds.Clear();
    }

    public void NotifyChoiceExecuted(Decision decision, int choiceIndex, int actionId = 0)
    {
        if (actionId >= 0 && actionId < ActionSpace.ActionCount)
        {
            _histLastAction = (ushort)actionId;
            if (_histRoomSteps < ushort.MaxValue) _histRoomSteps++;
        }
        if (choiceIndex < 0 || choiceIndex >= decision.Actions.Count)
        {
            return;
        }
        LegalAction chosen = decision.Actions[choiceIndex];
        if (decision.Kind == DecisionKind.CardReward
            && decision.Context is CardRewardContext crCtx
            && (chosen.Verb is Verb.Skip or Verb.Cancel
                || (chosen.Verb == Verb.ChooseOption && chosen.Source.Kind == RefKind.CardRewardAlt)))
        {
            _skippedCardRewards.Add(crCtx.Reward);
        }
    }

    /// <summary>
    /// Canonical card-class provider required by SpireHost.Driver.Combat for pile-sourced
    /// CARD_SELECT prompts (prevents leaking draw-pile order).
    /// </summary>
    public void CanonicalCardClasses(
        RunContext ctx,
        IReadOnlyList<CardModel> cards,
        PileType pile,
        int seat,
        bool unpoweredPreviews,
        List<CardModel> classes,
        List<int> counts)
    {
        classes.Clear();
        counts.Clear();
        if (cards.Count == 0)
        {
            return;
        }

        var groups = new Dictionary<(ushort CardId, byte Upg, byte CostKind, short Cost, ushort Ench, ushort Affl), (CardModel Rep, int Count)>();
        for (int i = 0; i < cards.Count; i++)
        {
            CardModel c = cards[i];
            CardToken tok = ProjectCard(c, playable: false);
            var key = (tok.CardId, tok.UpgradeLevel, (byte)tok.CostKind, tok.Cost, tok.EnchantmentId, tok.AfflictionId);
            if (groups.TryGetValue(key, out var existing))
            {
                groups[key] = (existing.Rep, existing.Count + 1);
            }
            else
            {
                groups[key] = (c, 1);
            }
        }

        foreach (var kv in groups
            .OrderBy(k => k.Key.CardId)
            .ThenBy(k => k.Key.Upg)
            .ThenBy(k => k.Key.CostKind)
            .ThenBy(k => k.Key.Cost)
            .ThenBy(k => k.Key.Ench)
            .ThenBy(k => k.Key.Affl))
        {
            classes.Add(kv.Value.Rep);
            counts.Add(kv.Value.Count);
        }
    }

    public HeadlessProjection ProjectDecision(RunContext ctx, Decision decision)
    {
        RunState runState = ctx.Run;
        Player player = decision.ActingSeat >= 0 && decision.ActingSeat < runState.Players.Count
            ? runState.Players[decision.ActingSeat]
            : ctx.LocalPlayer;

        bool inCombat = CombatManager.Instance.IsInProgress;
        CombatState? combatState = inCombat ? CombatManager.Instance.DebugOnlyGetState() : null;
        PlayerCombatState? pcs = combatState != null ? player.PlayerCombatState : null;

        var enemies = new List<Creature>();
        var allies = new List<Creature>();
        if (combatState != null)
        {
            foreach (Creature enemy in combatState.Enemies)
            {
                if (enemy.IsAlive && enemies.Count < ObservationLimits.MaxEnemies)
                {
                    enemies.Add(enemy);
                }
            }
            foreach (Creature ally in combatState.Allies)
            {
                if (ally != player.Creature && ally.IsAlive && allies.Count < ObservationLimits.MaxAllies)
                {
                    allies.Add(ally);
                }
            }
        }

        var (mapState, coordToCanonicalIndex) = ProjectMap(runState);

        bool[] mask = new bool[ActionSpace.ActionCount];
        int[] actionMap = new int[ActionSpace.ActionCount];
        Array.Fill(actionMap, -1);

        // Pre-scan hand playability & potion usability directly from decision.Actions so the
        // observation tokens and action mask are 100% authoritative with SpireHost.Driver.
        var playableHandSlots = new HashSet<int>();
        var usablePotionSlots = new HashSet<int>();
        var discardablePotionSlots = new HashSet<int>();

        for (int ci = 0; ci < decision.Actions.Count; ci++)
        {
            LegalAction act = decision.Actions[ci];
            if (act.Verb == Verb.PlayCard && act.Source.Kind == RefKind.Card)
            {
                int handSlot = act.Source.Index;
                if (handSlot >= 0 && handSlot < ActionSpace.HandSlots)
                {
                    playableHandSlots.Add(handSlot);
                    int targetSlot = MapTargetSlot(act.Target, player, enemies, allies);
                    if (targetSlot >= 0)
                    {
                        int actionId = ActionSpace.PlayCard(handSlot, targetSlot);
                        if (actionMap[actionId] < 0)
                        {
                            mask[actionId] = true;
                            actionMap[actionId] = ci;
                        }
                    }
                }
            }
            else if (act.Verb == Verb.UsePotion && act.Source.Kind == RefKind.PotionSlot)
            {
                int potionSlot = act.Source.Index;
                if (potionSlot >= 0 && potionSlot < ActionSpace.PotionSlots)
                {
                    usablePotionSlots.Add(potionSlot);
                    int targetSlot = MapTargetSlot(act.Target, player, enemies, allies);
                    if (targetSlot >= 0)
                    {
                        int actionId = ActionSpace.UsePotion(potionSlot, targetSlot);
                        if (actionMap[actionId] < 0)
                        {
                            mask[actionId] = true;
                            actionMap[actionId] = ci;
                        }
                    }
                }
            }
            else if (act.Verb == Verb.DiscardPotion && act.Source.Kind == RefKind.PotionSlot)
            {
                int potionSlot = act.Source.Index;
                if (potionSlot >= 0 && potionSlot < ActionSpace.PotionSlots)
                {
                    discardablePotionSlots.Add(potionSlot);
                    int actionId = ActionSpace.DiscardPotion(potionSlot);
                    if (actionMap[actionId] < 0)
                    {
                        mask[actionId] = true;
                        actionMap[actionId] = ci;
                    }
                }
            }
            else if (act.Verb == Verb.EndTurn)
            {
                mask[ActionSpace.EndTurnOrConfirm] = true;
                actionMap[ActionSpace.EndTurnOrConfirm] = ci;
            }
        }

        // Build ScreenKind, ContextId, CardSelect bounds, and Options.
        var options = new List<OptionToken>();
        ScreenKind screenKind = MapScreenKind(decision.Kind);
        ushort contextId = ResolveContextId(decision, runState, combatState);
        byte selectMin = 0;
        byte selectMax = 0;
        byte selectedCount = 0;

        if (decision.Kind == DecisionKind.CardSelect && decision.Context is CardSelectContext csCtx)
        {
            selectMin = (byte)Math.Clamp(csCtx.MinSelect, 0, byte.MaxValue);
            selectMax = (byte)Math.Clamp(csCtx.MaxSelect, 0, byte.MaxValue);
            selectedCount = (byte)Math.Clamp(csCtx.Picked.Count, 0, byte.MaxValue);
        }

        // Map all non-combat / option-slot actions from decision.Actions into SelectOption(0..63).
        for (int ci = 0; ci < decision.Actions.Count; ci++)
        {
            LegalAction act = decision.Actions[ci];
            if (act.Verb is Verb.PlayCard or Verb.UsePotion or Verb.DiscardPotion or Verb.EndTurn or Verb.UndoEndTurn)
            {
                continue;
            }

            if (act.Verb == Verb.ConfirmSelection && decision.Kind == DecisionKind.CardSelect)
            {
                mask[ActionSpace.EndTurnOrConfirm] = true;
                actionMap[ActionSpace.EndTurnOrConfirm] = ci;
            }

            if (options.Count >= ObservationLimits.MaxChoices)
            {
                continue;
            }

            // Mirror Godot FairPlayProjector: once a CardReward has been opened and explicitly
            // skipped on this Reward screen, expose it as disabled so stochastic exploration
            // cannot bounce CardReward <-> Skip into a stall cycle.
            bool isAlreadySkippedCardReward = decision.Kind == DecisionKind.Reward
                && act.Verb == Verb.ChooseOption
                && act.Source.Kind == RefKind.Reward
                && act.Source.Reward is CardReward cr
                && _skippedCardRewards.Contains(cr);

            OptionToken opt = BuildOptionToken(decision, act, player, coordToCanonicalIndex);
            if (isAlreadySkippedCardReward)
            {
                opt.Enabled = 0;
            }
            int optSlot = options.Count;
            options.Add(opt);
            if (!isAlreadySkippedCardReward)
            {
                int actionId = ActionSpace.SelectOption(optSlot);
                mask[actionId] = true;
                actionMap[actionId] = ci;
            }
        }

        // Defensive guarantee: if any legal action existed in decision.Actions but wasn't mapped
        // (e.g., an exotic verb or target slot edge case), map choice 0 cleanly so mask is never empty.
        bool anyLegal = false;
        for (int i = 0; i < mask.Length; i++)
        {
            if (mask[i])
            {
                anyLegal = true;
                break;
            }
        }
        if (!anyLegal && decision.Actions.Count > 0)
        {
            if (options.Count < ObservationLimits.MaxChoices)
            {
                int slot = options.Count;
                options.Add(new OptionToken { OptionKind = OptionKind.Proceed, Enabled = 1 });
                int aid = ActionSpace.SelectOption(slot);
                mask[aid] = true;
                actionMap[aid] = 0;
            }
            else
            {
                mask[ActionSpace.EndTurnOrConfirm] = true;
                actionMap[ActionSpace.EndTurnOrConfirm] = 0;
            }
            anyLegal = true;
        }

        // Hand tokens.
        var handTokens = new List<CardToken>();
        if (pcs != null)
        {
            for (int hi = 0; hi < pcs.Hand.Cards.Count && hi < ObservationLimits.MaxHandCards; hi++)
            {
                handTokens.Add(ProjectCard(pcs.Hand.Cards[hi], playableHandSlots.Contains(hi)));
            }
        }

        // Potion tokens.
        var potionTokens = new List<PotionToken>();
        for (int pi = 0; pi < player.PotionSlots.Count && pi < ObservationLimits.MaxPotions; pi++)
        {
            PotionModel? potion = player.PotionSlots[pi];
            if (potion == null)
            {
                potionTokens.Add(new PotionToken
                {
                    PotionId = 0,
                    TargetKind = CardTargetKind.None,
                    Usable = 0,
                    Discardable = 0
                });
            }
            else
            {
                potionTokens.Add(new PotionToken
                {
                    PotionId = VocabId(potion.Id),
                    TargetKind = MapTargetType(potion.TargetType),
                    Usable = usablePotionSlots.Contains(pi) ? (byte)1 : (byte)0,
                    Discardable = discardablePotionSlots.Contains(pi) ? (byte)1 : (byte)0
                });
            }
        }

        // Fair-play dominated action pruning (mirrors SpireNet cycle.py):
        // 1) On Reward screens, claim deck-addition / gold-gain relics before Card/Gold rewards.
        // 2) Mask strictly dominated DiscardPotion when other legal actions exist and no potion
        //    replacement opportunity (full belt + PotionReward/ShopPotion) is present.
        ApplyFairPlayDominatedActionFilter(screenKind, options, potionTokens, player, mask);

        return FinalizeProjection(
            runState,
            player,
            combatState,
            pcs,
            enemies,
            allies,
            mapState,
            handTokens,
            potionTokens,
            options,
            screenKind,
            contextId,
            selectMin,
            selectMax,
            selectedCount,
            mask,
            actionMap,
            isDecisionReady: anyLegal,
            isRunOver: false,
            outcome: RunOutcome.None);
    }

    private void ApplyFairPlayDominatedActionFilter(
        ScreenKind screenKind,
        List<OptionToken> options,
        List<PotionToken> potionTokens,
        Player player,
        bool[] mask)
    {
        if (screenKind == ScreenKind.Reward && options.Count > 0)
        {
            bool hasCardRelic = false;
            bool hasGoldRelic = false;
            for (int i = 0; i < options.Count; i++)
            {
                OptionToken o = options[i];
                if (o.Enabled != 1 || o.OptionKind != OptionKind.RelicReward) continue;
                int aid = ActionSpace.SelectOption(i);
                if (!mask[aid]) continue;
                if (_relicBeforeCardIds.Contains(o.EntityId)) hasCardRelic = true;
                if (_relicBeforeGoldIds.Contains(o.EntityId)) hasGoldRelic = true;
            }
            if (hasCardRelic)
            {
                for (int i = 0; i < options.Count; i++)
                {
                    if (options[i].OptionKind == OptionKind.CardReward)
                    {
                        mask[ActionSpace.SelectOption(i)] = false;
                    }
                }
            }
            if (hasGoldRelic)
            {
                bool hasEctoplasm = false;
                if (_ectoplasmRelicId != 0)
                {
                    foreach (RelicModel r in player.Relics)
                    {
                        if (VocabId(r.Id) == _ectoplasmRelicId) { hasEctoplasm = true; break; }
                    }
                }
                if (!hasEctoplasm)
                {
                    for (int i = 0; i < options.Count; i++)
                    {
                        if (options[i].OptionKind == OptionKind.GoldReward)
                        {
                            mask[ActionSpace.SelectOption(i)] = false;
                        }
                    }
                }
            }
        }

        // Mask pointless potion discard unless belt is full AND a potion acquisition option is available.
        bool hasNonDiscard = false;
        for (int i = 0; i < ActionSpace.DiscardPotionStart; i++)
        {
            if (mask[i]) { hasNonDiscard = true; break; }
        }
        if (!hasNonDiscard)
        {
            for (int i = ActionSpace.SelectOptionStart; i < ActionSpace.ActionCount; i++)
            {
                if (mask[i]) { hasNonDiscard = true; break; }
            }
        }
        if (hasNonDiscard)
        {
            bool beltFull = potionTokens.Count > 0;
            for (int i = 0; i < potionTokens.Count; i++)
            {
                if (potionTokens[i].PotionId == 0) { beltFull = false; break; }
            }
            bool potionOfferPresent = false;
            if (beltFull)
            {
                for (int i = 0; i < options.Count; i++)
                {
                    OptionToken o = options[i];
                    if (o.Enabled == 1 && o.OptionKind is OptionKind.PotionReward or OptionKind.ShopPotion)
                    {
                        potionOfferPresent = true;
                        break;
                    }
                }
            }
            if (!potionOfferPresent)
            {
                for (int p = 0; p < ActionSpace.PotionSlots; p++)
                {
                    mask[ActionSpace.DiscardPotion(p)] = false;
                }
            }
        }
    }

    public HeadlessProjection ProjectTerminal(RunContext ctx, EpisodeResult provisional)
    {
        RunState runState = ctx.Run;
        Player player = ctx.LocalPlayer;
        RunOutcome outcome = provisional.Outcome switch
        {
            EpisodeOutcome.Win => RunOutcome.Victory,
            EpisodeOutcome.Loss => RunOutcome.Defeat,
            _ => RunOutcome.Abandoned,
        };

        var (mapState, _) = ProjectMap(runState);
        var potionTokens = new List<PotionToken>();
        for (int pi = 0; pi < player.PotionSlots.Count && pi < ObservationLimits.MaxPotions; pi++)
        {
            PotionModel? potion = player.PotionSlots[pi];
            potionTokens.Add(potion == null
                ? new PotionToken()
                : new PotionToken
                {
                    PotionId = VocabId(potion.Id),
                    TargetKind = MapTargetType(potion.TargetType),
                    Usable = 0,
                    Discardable = 0
                });
        }

        bool[] mask = new bool[ActionSpace.ActionCount];
        int[] actionMap = new int[ActionSpace.ActionCount];
        Array.Fill(actionMap, -1);

        return FinalizeProjection(
            runState,
            player,
            combatState: null,
            pcs: null,
            enemies: new List<Creature>(),
            allies: new List<Creature>(),
            mapState,
            handTokens: new List<CardToken>(),
            potionTokens,
            options: new List<OptionToken>(),
            screenKind: ScreenKind.GameOver,
            contextId: 0,
            selectMin: 0,
            selectMax: 0,
            selectedCount: 0,
            mask,
            actionMap,
            isDecisionReady: false,
            isRunOver: true,
            outcome: outcome);
    }

    private HeadlessProjection FinalizeProjection(
        RunState runState,
        Player player,
        CombatState? combatState,
        PlayerCombatState? pcs,
        List<Creature> enemies,
        List<Creature> allies,
        MapState mapState,
        List<CardToken> handTokens,
        List<PotionToken> potionTokens,
        List<OptionToken> options,
        ScreenKind screenKind,
        ushort contextId,
        byte selectMin,
        byte selectMax,
        byte selectedCount,
        bool[] mask,
        int[] actionMap,
        bool isDecisionReady,
        bool isRunOver,
        RunOutcome outcome)
    {
        ushort bossEncounterId = runState.Act?.BossEncounter != null
            ? VocabId(runState.Act.BossEncounter.Id)
            : (ushort)0;
        ushort secondBossEncounterId = runState.Act?.SecondBossEncounter != null
            ? VocabId(runState.Act.SecondBossEncounter.Id)
            : (ushort)0;

        if (runState.CurrentActIndex != _histAct || runState.TotalFloor != _histFloor)
        {
            _histAct = runState.CurrentActIndex;
            _histFloor = runState.TotalFloor;
            _histRoomSteps = 0;
            _histLastAction = 0;
            _parentScreenKind = ScreenKind.Combat;
            _parentItemIds.Clear();
        }
        if (screenKind is ScreenKind.Shop or ScreenKind.Reward)
        {
            _parentScreenKind = screenKind;
            _parentItemIds.Clear();
            foreach (OptionToken o in options)
            {
                if (o.Enabled == 1 && o.EntityId > 1 && _parentItemIds.Count < ObservationLimits.MaxParentItems)
                {
                    _parentItemIds.Add(o.EntityId);
                }
            }
        }

        int removalsUsed = Math.Max(0, player.ExtraFields.CardShopRemovalsUsed);
        int removalPrice = 75 + 25 * removalsUsed;
        byte actCombatsDone = 0;
        byte actElitesDone = 0;
        ushort lastEliteId = 0;
        IReadOnlyList<IReadOnlyList<MapPointHistoryEntry>> history = runState.MapPointHistory;
        if (runState.CurrentActIndex >= 0 && runState.CurrentActIndex < history.Count)
        {
            IReadOnlyList<MapPointHistoryEntry> actHist = history[runState.CurrentActIndex];
            for (int hi = 0; hi < actHist.Count; hi++)
            {
                MapPointHistoryEntry entry = actHist[hi];
                if (entry.MapPointType == MapPointType.Monster)
                {
                    if (actCombatsDone < byte.MaxValue) actCombatsDone++;
                }
                else if (entry.MapPointType == MapPointType.Elite)
                {
                    if (actElitesDone < byte.MaxValue) actElitesDone++;
                    if (entry.Rooms.Count > 0 && entry.Rooms[0].ModelId is { } eliteModelId)
                    {
                        lastEliteId = VocabId(eliteModelId);
                    }
                }
            }
        }

        var snapshot = new ObservationSnapshot
        {
            Summary = new SummaryState
            {
                ScreenKind = screenKind,
                ActIndex = (byte)Math.Clamp(runState.CurrentActIndex, 0, byte.MaxValue),
                AscensionLevel = (byte)Math.Clamp(runState.AscensionLevel, 0, byte.MaxValue),
                RunOutcome = outcome,
                ActFloor = (ushort)Math.Clamp(runState.ActFloor, 0, ushort.MaxValue),
                TotalFloor = (ushort)Math.Clamp(runState.TotalFloor, 0, ushort.MaxValue),
                ContextId = contextId,
                SelectMin = selectMin,
                SelectMax = selectMax,
                SelectedCount = selectedCount,
                PlayerCount = (byte)Math.Clamp(runState.Players.Count, 1, byte.MaxValue),
                BossEncounterId = bossEncounterId,
                SecondBossEncounterId = secondBossEncounterId,
                ShopRemovalCount = (byte)Math.Clamp(removalsUsed, 0, byte.MaxValue),
                ShopRemovalPrice = (ushort)Math.Clamp(removalPrice, 0, ushort.MaxValue),
                ActCombatsDone = actCombatsDone,
                ActElitesDone = actElitesDone,
                LastEliteId = lastEliteId,
                HistoryRoomSteps = _histRoomSteps,
                HistoryLastAction = _histLastAction,
                HistoryDeclinedRewards = (byte)Math.Clamp(_skippedCardRewards.Count, 0, byte.MaxValue)
            },
            Player = ProjectPlayer(player, pcs, potionTokens),
            Combat = ProjectCombat(combatState, pcs, handTokens, allies, enemies),
            Map = mapState,
            Choices = new ChoiceState
            {
                Options = options,
                ParentScreenKind = screenKind == ScreenKind.CardSelect ? _parentScreenKind : ScreenKind.Combat,
                ParentItemIds = screenKind == ScreenKind.CardSelect ? new List<ushort>(_parentItemIds) : new List<ushort>()
            }
        };

        ObservationSnapshot canonical = ObservationCanonicalizer.Normalize(snapshot);

        int totalEnemyHp = 0;
        foreach (Creature enemy in enemies)
        {
            totalEnemyHp += Math.Max(0, enemy.CurrentHp);
        }

        int deckSize = 0;
        int upgradedCardCount = 0;
        foreach (CardModel deckCard in player.Deck.Cards)
        {
            if (deckCard.Type is not (CardType.Curse or CardType.Status or CardType.Quest))
            {
                deckSize++;
            }
            if (deckCard.CurrentUpgradeLevel > 0)
            {
                upgradedCardCount += deckCard.CurrentUpgradeLevel;
            }
        }

        int potionCount = 0;
        foreach (PotionModel? pot in player.PotionSlots)
        {
            if (pot != null)
            {
                potionCount++;
            }
        }

        bool hasUnclaimedFreeReward = screenKind == ScreenKind.Reward && options.Any(o =>
            o.Enabled == 1 && o.OptionKind is OptionKind.GoldReward or OptionKind.RelicReward);

        return new HeadlessProjection
        {
            Snapshot = canonical,
            AuthoritativeActionMask = mask,
            ActionIdToChoiceIndex = actionMap,
            IsDecisionReady = isDecisionReady,
            IsRunOver = isRunOver,
            InCombat = combatState != null,
            Outcome = outcome,
            LocalPlayerHp = player.Creature.CurrentHp,
            LocalPlayerMaxHp = player.Creature.MaxHp,
            LocalPlayerGold = player.Gold,
            TotalFloor = runState.TotalFloor,
            AliveEnemies = enemies.Count,
            TotalEnemyHp = totalEnemyHp,
            DeckSize = deckSize,
            UpgradedCardCount = upgradedCardCount,
            RelicCount = player.Relics.Count,
            PotionCount = potionCount,
            HasUnclaimedFreeReward = hasUnclaimedFreeReward
        };
    }

    private OptionToken BuildOptionToken(
        Decision decision,
        LegalAction act,
        Player player,
        Dictionary<MapCoord, int> coordToCanonicalIndex)
    {
        switch (act.Verb)
        {
            case Verb.Travel when act.Source.Kind == RefKind.MapPoint:
            {
                int canonicalIdx = coordToCanonicalIndex.TryGetValue(act.Source.MapPoint.coord, out int idx) ? idx : 0;
                return new OptionToken
                {
                    OptionKind = OptionKind.MapChoice,
                    Enabled = 1,
                    Amount = canonicalIdx
                };
            }
            case Verb.SelectCard when act.Source.Kind == RefKind.Card:
            {
                CardModel card = act.Source.Card;
                (sbyte costDelta, short dmgDelta, short blkDelta) = decision.Kind == DecisionKind.CardSelect
                    && (CardSelectKind)decision.SubKind is CardSelectKind.DeckUpgrade or CardSelectKind.HandUpgrade
                    ? ComputeUpgradePreviewDeltas(card)
                    : ((sbyte)0, (short)0, (short)0);
                return new OptionToken
                {
                    OptionKind = OptionKind.CardSelectChoice,
                    EntityId = VocabId(card.Id),
                    UpgradeLevel = (byte)Math.Clamp(card.CurrentUpgradeLevel, 0, byte.MaxValue),
                    Enabled = 1,
                    EnchantmentId = card.Enchantment != null ? VocabId(card.Enchantment.Id) : (ushort)0,
                    PreviewCostDelta = costDelta,
                    PreviewDamageDelta = dmgDelta,
                    PreviewBlockDelta = blkDelta
                };
            }
            case Verb.PickOfferCard when act.Source.Kind == RefKind.Card:
            {
                CardModel card = act.Source.Card;
                return new OptionToken
                {
                    OptionKind = OptionKind.CardReward,
                    EntityId = VocabId(card.Id),
                    UpgradeLevel = (byte)Math.Clamp(card.CurrentUpgradeLevel, 0, byte.MaxValue),
                    Enabled = 1,
                    EnchantmentId = card.Enchantment != null ? VocabId(card.Enchantment.Id) : (ushort)0
                };
            }
            case Verb.ConfirmSelection:
                return new OptionToken { OptionKind = OptionKind.Confirm, Enabled = 1 };
            case Verb.Skip:
            case Verb.Cancel:
                return new OptionToken { OptionKind = OptionKind.Skip, Enabled = 1 };
            case Verb.Proceed:
                return new OptionToken
                {
                    OptionKind = decision.Kind == DecisionKind.Shop ? OptionKind.Leave : OptionKind.Proceed,
                    Enabled = 1
                };
            case Verb.OpenChest:
                return new OptionToken { OptionKind = OptionKind.Proceed, Enabled = 1 };
            case Verb.CrystalClick:
                return new OptionToken
                {
                    OptionKind = OptionKind.EventOption,
                    EntityId = _vocab.GetId("EVENT.CRYSTAL_SPHERE"),
                    Enabled = 1,
                    Amount = act.Source.Index
                };
            case Verb.ChooseOption:
                return BuildChooseOptionToken(decision, act, player);
            default:
                return new OptionToken { OptionKind = OptionKind.Proceed, Enabled = 1 };
        }
    }

    private OptionToken BuildChooseOptionToken(Decision decision, LegalAction act, Player player)
    {
        switch (act.Source.Kind)
        {
            case RefKind.Reward:
            {
                Reward reward = act.Source.Reward;
                if (reward is CardReward)
                {
                    return new OptionToken { OptionKind = OptionKind.CardReward, Enabled = 1 };
                }
                if (reward is RelicReward relicReward)
                {
                    return new OptionToken
                    {
                        OptionKind = OptionKind.RelicReward,
                        EntityId = relicReward.Relic != null ? VocabId(relicReward.Relic.Id) : (ushort)0,
                        Enabled = 1
                    };
                }
                if (reward is PotionReward potionReward)
                {
                    return new OptionToken
                    {
                        OptionKind = OptionKind.PotionReward,
                        EntityId = potionReward.Potion != null ? VocabId(potionReward.Potion.Id) : (ushort)0,
                        Enabled = 1
                    };
                }
                if (reward is GoldReward goldReward)
                {
                    return new OptionToken
                    {
                        OptionKind = OptionKind.GoldReward,
                        Enabled = 1,
                        Amount = goldReward.Amount
                    };
                }
                return new OptionToken { OptionKind = OptionKind.Proceed, Enabled = 1 };
            }
            case RefKind.ShopEntry:
            {
                MerchantEntry entry = act.Source.ShopEntry;
                if (entry is MerchantCardEntry cardEntry && cardEntry.CreationResult != null)
                {
                    CardModel card = cardEntry.CreationResult.Card;
                    return new OptionToken
                    {
                        OptionKind = OptionKind.ShopCard,
                        EntityId = VocabId(card.Id),
                        UpgradeLevel = (byte)Math.Clamp(card.CurrentUpgradeLevel, 0, byte.MaxValue),
                        Price = entry.Cost,
                        Enabled = 1,
                        EnchantmentId = card.Enchantment != null ? VocabId(card.Enchantment.Id) : (ushort)0
                    };
                }
                if (entry is MerchantRelicEntry relicEntry && relicEntry.Model != null)
                {
                    return new OptionToken
                    {
                        OptionKind = OptionKind.ShopRelic,
                        EntityId = VocabId(relicEntry.Model.Id),
                        Price = entry.Cost,
                        Enabled = 1
                    };
                }
                if (entry is MerchantPotionEntry potionEntry && potionEntry.Model != null)
                {
                    return new OptionToken
                    {
                        OptionKind = OptionKind.ShopPotion,
                        EntityId = VocabId(potionEntry.Model.Id),
                        Price = entry.Cost,
                        Enabled = 1
                    };
                }
                if (entry is MerchantCardRemovalEntry)
                {
                    return new OptionToken
                    {
                        OptionKind = OptionKind.ShopCardRemoval,
                        Price = entry.Cost,
                        Enabled = 1
                    };
                }
                return new OptionToken { OptionKind = OptionKind.Proceed, Price = entry.Cost, Enabled = 1 };
            }
            case RefKind.RestOption:
            {
                string slug = StringHelper.Slugify(act.Source.RestOption.GetType().Name);
                return new OptionToken
                {
                    OptionKind = OptionKind.RestOption,
                    EntityId = _vocab.GetId($"REST_SITE_OPTION.{slug}"),
                    Enabled = 1
                };
            }
            case RefKind.EventOption:
            {
                var opt = act.Source.EventOption;
                ushort eventId = decision.Context is EventContext evCtx && evCtx.Event != null
                    ? VocabId(evCtx.Event.Id)
                    : (ushort)0;
                ushort relicId = opt.Relic != null ? VocabId(opt.Relic.Id) : (ushort)0;
                uint flags = ComputeEventOptionFlags(opt, player);
                return new OptionToken
                {
                    OptionKind = opt.IsProceed ? OptionKind.Proceed : OptionKind.EventOption,
                    EntityId = eventId,
                    Enabled = 1,
                    Amount = Math.Max(0, act.Source.Index),
                    EnchantmentId = relicId,
                    OptionFlags = flags
                };
            }
            case RefKind.TreasureRelic:
            {
                RelicModel relic = act.Source.Relic;
                return new OptionToken
                {
                    OptionKind = OptionKind.RelicReward,
                    EntityId = VocabId(relic.Id),
                    Enabled = 1
                };
            }
            case RefKind.CardRewardAlt:
                return new OptionToken { OptionKind = OptionKind.Skip, Enabled = 1, Amount = act.Source.Index };
            case RefKind.Bundle:
                return new OptionToken { OptionKind = OptionKind.CardSelectChoice, Enabled = 1, Amount = act.Source.Index };
            case RefKind.ConfirmChoice:
                return new OptionToken
                {
                    OptionKind = act.Source.Index == 1 ? OptionKind.Confirm : OptionKind.Skip,
                    Enabled = 1
                };
            default:
                return new OptionToken { OptionKind = OptionKind.Proceed, Enabled = 1 };
        }
    }

    private static int MapTargetSlot(
        GameRef target,
        Player localPlayer,
        List<Creature> enemies,
        List<Creature> allies)
    {
        if (target.IsNone || target.Kind != RefKind.Creature)
        {
            return 0;
        }
        Creature creature = target.Creature;
        if (creature == localPlayer.Creature || creature == localPlayer.Osty)
        {
            return 0;
        }
        for (int i = 0; i < enemies.Count; i++)
        {
            if (enemies[i] == creature)
            {
                return ActionSpace.EnemyTargetStart + i;
            }
        }
        for (int i = 0; i < allies.Count; i++)
        {
            if (allies[i] == creature)
            {
                return ActionSpace.AllyTargetStart + i;
            }
        }
        return -1;
    }

    private static ScreenKind MapScreenKind(DecisionKind kind) => kind switch
    {
        DecisionKind.Combat => ScreenKind.Combat,
        DecisionKind.Map => ScreenKind.Map,
        DecisionKind.Event or DecisionKind.Crystal => ScreenKind.Event,
        DecisionKind.Shop => ScreenKind.Shop,
        DecisionKind.Reward or DecisionKind.CardReward or DecisionKind.Treasure => ScreenKind.Reward,
        DecisionKind.Rest => ScreenKind.RestSite,
        DecisionKind.CardSelect or DecisionKind.Bundle or DecisionKind.Confirm => ScreenKind.CardSelect,
        DecisionKind.Terminal => ScreenKind.GameOver,
        _ => ScreenKind.Map
    };

    private ushort ResolveContextId(Decision decision, RunState runState, CombatState? combatState)
    {
        return decision.Kind switch
        {
            DecisionKind.Combat => combatState?.Encounter != null
                ? VocabId(combatState.Encounter.Id)
                : _vocab.GetId("SCREEN_CONTEXT.COMBAT"),
            DecisionKind.Map => _vocab.GetId("SCREEN_CONTEXT.MAP"),
            DecisionKind.Reward or DecisionKind.CardReward => _vocab.GetId("SCREEN_CONTEXT.REWARD"),
            DecisionKind.Treasure => _vocab.GetId("SCREEN_CONTEXT.TREASURE"),
            DecisionKind.Shop => _vocab.GetId("SCREEN_CONTEXT.SHOP"),
            DecisionKind.Rest => _vocab.GetId("SCREEN_CONTEXT.REST_SITE"),
            DecisionKind.Crystal => _vocab.GetId("EVENT.CRYSTAL_SPHERE"),
            DecisionKind.Event => decision.Context is EventContext evCtx && evCtx.Event != null
                ? VocabId(evCtx.Event.Id)
                : (ushort)0,
            DecisionKind.CardSelect => (CardSelectKind)decision.SubKind switch
            {
                CardSelectKind.DeckUpgrade or CardSelectKind.HandUpgrade => _vocab.GetId("CARD_SELECT_CONTEXT.TO_UPGRADE"),
                CardSelectKind.DeckTransform => _vocab.GetId("CARD_SELECT_CONTEXT.TO_TRANSFORM"),
                CardSelectKind.DeckEnchant => _vocab.GetId("CARD_SELECT_CONTEXT.TO_ENCHANT"),
                CardSelectKind.Hand or CardSelectKind.HandDiscard => _vocab.GetId("CARD_SELECT_CONTEXT.FROM_HAND"),
                CardSelectKind.DeckRemoval or CardSelectKind.DeckGeneric => _vocab.GetId("CARD_SELECT_CONTEXT.FROM_DECK"),
                _ => _vocab.GetId("CARD_SELECT_CONTEXT.GENERIC")
            },
            _ => (ushort)0
        };
    }

    private PlayerState ProjectPlayer(Player player, PlayerCombatState? pcs, List<PotionToken> potionTokens)
    {
        var powers = ProjectPowers(player.Creature);
        var relics = new List<RelicToken>();
        foreach (RelicModel relic in player.Relics)
        {
            if (relics.Count >= ObservationLimits.MaxRelics)
            {
                break;
            }
            relics.Add(new RelicToken
            {
                RelicId = VocabId(relic.Id),
                StackCount = relic.StackCount,
                Counter = relic.ShowCounter ? relic.DisplayAmount : 0,
                UsedUp = relic.IsUsedUp ? (byte)1 : (byte)0,
                TriggerArmed = relic.Status == RelicStatus.Active ? (byte)1 : (byte)0
            });
        }

        var orbs = new List<OrbToken>();
        byte orbSlots = 0;
        byte arrowSlots = 0;
        byte availableArrows = 0;
        if (pcs != null)
        {
            orbSlots = (byte)Math.Clamp(pcs.OrbQueue.Capacity, 0, byte.MaxValue);
            foreach (OrbModel orb in pcs.OrbQueue.Orbs)
            {
                if (orbs.Count >= ObservationLimits.MaxOrbs)
                {
                    break;
                }
                orbs.Add(new OrbToken
                {
                    OrbId = VocabId(orb.Id),
                    PassiveValue = (int)orb.PassiveVal,
                    EvokeValue = (int)orb.EvokeVal
                });
            }
            arrowSlots = (byte)Math.Clamp(pcs.Arrows.Count, 0, byte.MaxValue);
            availableArrows = (byte)Math.Clamp(pcs.AvailableArrowCount, 0, byte.MaxValue);
        }

        var masterDeck = new List<CardToken>();
        foreach (CardModel card in player.Deck.Cards)
        {
            if (masterDeck.Count >= ObservationLimits.MaxPileCards)
            {
                break;
            }
            masterDeck.Add(ProjectCard(card, playable: false));
        }

        return new PlayerState
        {
            CharacterId = VocabId(player.Character.Id),
            Hp = player.Creature.CurrentHp,
            MaxHp = player.Creature.MaxHp,
            Block = player.Creature.Block,
            Energy = pcs?.Energy ?? 0,
            MaxEnergy = pcs?.MaxEnergy ?? player.MaxEnergy,
            Stars = pcs?.Stars ?? 0,
            OrbSlots = orbSlots,
            ArrowSlots = arrowSlots,
            AvailableArrows = availableArrows,
            Gold = player.Gold,
            PotionSlots = potionTokens,
            Powers = powers,
            Relics = relics,
            Orbs = orbs,
            MasterDeck = masterDeck
        };
    }

    private CombatView ProjectCombat(
        CombatState? combatState,
        PlayerCombatState? pcs,
        List<CardToken> handTokens,
        List<Creature> allies,
        List<Creature> enemies)
    {
        if (combatState == null || pcs == null)
        {
            return new CombatView();
        }

        // Strict unordered draw-pile multiset (never encode draw order).
        var drawCounts = new Dictionary<(ushort CardId, byte UpgradeLevel), int>();
        foreach (CardModel card in pcs.DrawPile.Cards)
        {
            var key = (VocabId(card.Id), (byte)Math.Clamp(card.CurrentUpgradeLevel, 0, byte.MaxValue));
            drawCounts.TryGetValue(key, out int count);
            drawCounts[key] = count + 1;
        }
        var drawPile = drawCounts
            .OrderBy(kv => kv.Key.CardId)
            .ThenBy(kv => kv.Key.UpgradeLevel)
            .Take(ObservationLimits.MaxDrawEntries)
            .Select(kv => new DrawPileEntry
            {
                CardId = kv.Key.CardId,
                UpgradeLevel = kv.Key.UpgradeLevel,
                Count = (ushort)Math.Clamp(kv.Value, 1, ushort.MaxValue)
            })
            .ToList();

        var discard = pcs.DiscardPile.Cards
            .Take(ObservationLimits.MaxPileCards)
            .Select(c => ProjectCard(c, playable: false))
            .ToList();
        var exhaust = pcs.ExhaustPile.Cards
            .Take(ObservationLimits.MaxPileCards)
            .Select(c => ProjectCard(c, playable: false))
            .ToList();

        var allyTokens = new List<AllyToken>(allies.Count);
        foreach (Creature ally in allies)
        {
            ushort id = ally.IsPlayer && ally.Player != null
                ? VocabId(ally.Player.Character.Id)
                : (ally.Monster != null ? VocabId(ally.Monster.Id) : VocabTable.UnknownId);
            allyTokens.Add(new AllyToken
            {
                MonsterId = id,
                IsPlayer = ally.IsPlayer ? (byte)1 : (byte)0,
                Hp = ally.CurrentHp,
                MaxHp = ally.MaxHp,
                Block = ally.Block,
                Powers = ProjectPowers(ally)
            });
        }

        var enemyTokens = new List<EnemyToken>(enemies.Count);
        foreach (Creature enemy in enemies)
        {
            (int passiveDmg, byte passiveLethal) = ComputeEnemyPassiveDamage(enemy);
            enemyTokens.Add(new EnemyToken
            {
                MonsterId = enemy.Monster != null ? VocabId(enemy.Monster.Id) : VocabTable.UnknownId,
                Hp = enemy.CurrentHp,
                MaxHp = enemy.MaxHp,
                Block = enemy.Block,
                Powers = ProjectPowers(enemy),
                VisibleIntent = ProjectVisibleIntent(enemy, combatState),
                PassiveTurnDamage = passiveDmg,
                PassiveLethal = passiveLethal
            });
        }

        var targetPreviews = ComputeHandTargetPreviews(pcs, handTokens, enemies);

        return new CombatView
        {
            TurnNumber = pcs.TurnNumber,
            RoundNumber = combatState.RoundNumber,
            Hand = handTokens,
            DrawPile = drawPile,
            DiscardPile = discard,
            ExhaustPile = exhaust,
            Allies = allyTokens,
            Enemies = enemyTokens,
            TargetPreviews = targetPreviews
        };
    }

    private static (int PassiveDamage, byte PassiveLethal) ComputeEnemyPassiveDamage(Creature enemy)
    {
        int poison = Math.Max(0, enemy.GetPowerAmount<PoisonPower>());
        int doom = Math.Max(0, enemy.GetPowerAmount<DoomPower>());
        int passiveDmg = poison;
        bool lethal = enemy.CurrentHp > 0 && (poison >= enemy.CurrentHp || doom >= enemy.CurrentHp);
        return (passiveDmg, lethal ? (byte)1 : (byte)0);
    }

    private static List<HandTargetPreview> ComputeHandTargetPreviews(
        PlayerCombatState pcs,
        List<CardToken> handTokens,
        List<Creature> enemies)
    {
        var previews = new List<HandTargetPreview>();
        int handCount = Math.Min(pcs.Hand.Cards.Count, Math.Min(handTokens.Count, ObservationLimits.MaxHandCards));
        int enemyCount = Math.Min(enemies.Count, ObservationLimits.MaxEnemies);
        if (handCount == 0 || enemyCount == 0) return previews;

        for (int hi = 0; hi < handCount; hi++)
        {
            if (handTokens[hi].Playable != 1) continue;
            CardModel card = pcs.Hand.Cards[hi];
            if (!card.DynamicVars.TryGetValue("Damage", out DynamicVar? dmgVar)) continue;
            int hits = 1;
            if (card.DynamicVars.TryGetValue("Repeat", out DynamicVar? repVar))
            {
                hits = Math.Max(1, (int)repVar.PreviewValue);
            }
            decimal saved = dmgVar.PreviewValue;
            try
            {
                for (int ei = 0; ei < enemyCount; ei++)
                {
                    if (previews.Count >= ObservationLimits.MaxTargetPreviews) break;
                    Creature enemy = enemies[ei];
                    if (enemy.CurrentHp <= 0) continue;
                    card.UpdateDynamicVarPreview(CardPreviewMode.Normal, enemy, card.DynamicVars);
                    int perHit = Math.Max(0, (int)dmgVar.PreviewValue);
                    int totalDmg = perHit * hits;
                    if (totalDmg <= 0) continue;
                    int effHp = enemy.CurrentHp + Math.Max(0, enemy.Block);
                    previews.Add(new HandTargetPreview
                    {
                        HandSlot = (byte)hi,
                        EnemySlot = (byte)ei,
                        Damage = totalDmg,
                        Lethal = totalDmg >= effHp ? (byte)1 : (byte)0
                    });
                }
            }
            catch
            {
                // Keep projection resilient on exotic dynamic cards.
            }
            finally
            {
                dmgVar.PreviewValue = saved;
            }
        }
        return previews;
    }

    private static (sbyte CostDelta, short DamageDelta, short BlockDelta) ComputeUpgradePreviewDeltas(CardModel card)
    {
        if (!card.IsUpgradable || card.CardScope == null) return (0, 0, 0);
        try
        {
            int curCost = card.EnergyCost.CostsX ? 0 : card.EnergyCost.GetAmountToSpend();
            int curDmg = card.DynamicVars.TryGetValue("Damage", out DynamicVar? cd) ? (int)cd.BaseValue : 0;
            int curBlk = card.DynamicVars.TryGetValue("Block", out DynamicVar? cb) ? (int)cb.BaseValue : 0;
            CardModel clone = card.CardScope.CloneCard(card);
            clone.UpgradeInternal();
            int upgCost = clone.EnergyCost.CostsX ? 0 : clone.EnergyCost.GetAmountToSpend();
            int upgDmg = clone.DynamicVars.TryGetValue("Damage", out DynamicVar? ud) ? (int)ud.BaseValue : 0;
            int upgBlk = clone.DynamicVars.TryGetValue("Block", out DynamicVar? ub) ? (int)ub.BaseValue : 0;
            return (
                (sbyte)Math.Clamp(upgCost - curCost, sbyte.MinValue, sbyte.MaxValue),
                (short)Math.Clamp(upgDmg - curDmg, short.MinValue, short.MaxValue),
                (short)Math.Clamp(upgBlk - curBlk, short.MinValue, short.MaxValue)
            );
        }
        catch
        {
            return (0, 0, 0);
        }
    }

    private List<PowerToken> ProjectPowers(Creature creature)
    {
        var powers = new List<PowerToken>();
        foreach (PowerModel power in creature.Powers)
        {
            if (power.IsVisible && powers.Count < ObservationLimits.MaxPowers)
            {
                powers.Add(new PowerToken
                {
                    PowerId = VocabId(power.Id),
                    Amount = power.Amount,
                    DisplayAmount = power.DisplayAmount
                });
            }
        }
        return powers;
    }

    private static VisibleIntentKind MapIntentType(IntentType intentType) => intentType switch
    {
        IntentType.Attack => VisibleIntentKind.Attack,
        IntentType.Defend => VisibleIntentKind.Defend,
        IntentType.Buff => VisibleIntentKind.Buff,
        IntentType.Debuff => VisibleIntentKind.Debuff,
        IntentType.CardDebuff => VisibleIntentKind.Debuff,
        IntentType.Escape => VisibleIntentKind.Escape,
        IntentType.Heal => VisibleIntentKind.Heal,
        IntentType.Summon => VisibleIntentKind.Summon,
        IntentType.Sleep => VisibleIntentKind.Sleep,
        IntentType.Stun => VisibleIntentKind.Stun,
        IntentType.StatusCard => VisibleIntentKind.StatusCard,
        IntentType.DeathBlow => VisibleIntentKind.DeathBlow,
        _ => VisibleIntentKind.Unknown
    };

    private static VisibleIntent ProjectVisibleIntent(Creature enemy, CombatState combatState)
    {
        IReadOnlyList<AbstractIntent>? intents = enemy.Monster?.NextMove?.Intents;
        if (intents == null || intents.Count == 0)
        {
            return new VisibleIntent { Kind = VisibleIntentKind.Unknown };
        }

        AbstractIntent primary = intents.FirstOrDefault(i =>
            i.IntentType is IntentType.Attack or IntentType.DeathBlow) ?? intents[0];
        if (primary is HiddenIntent || primary.IntentType is IntentType.Hidden or IntentType.Unknown)
        {
            return new VisibleIntent { Kind = VisibleIntentKind.Unknown };
        }

        VisibleIntentKind kind = MapIntentType(primary.IntentType);
        ushort intentFlags = 0;
        foreach (AbstractIntent intent in intents)
        {
            if (intent is HiddenIntent || intent.IntentType is IntentType.Hidden or IntentType.Unknown)
            {
                return new VisibleIntent { Kind = VisibleIntentKind.Unknown };
            }
            VisibleIntentKind mapped = MapIntentType(intent.IntentType);
            if (mapped != VisibleIntentKind.Unknown)
            {
                intentFlags |= (ushort)(1 << (int)mapped);
            }
        }

        int damage = 0;
        byte hits = 0;
        if (primary is AttackIntent attackIntent)
        {
            damage = attackIntent.GetSingleDamage(combatState.Allies, enemy);
            hits = (byte)Math.Clamp(Math.Max(1, attackIntent.Repeats), 1, byte.MaxValue);
        }

        int block = intents.Any(i => i.IntentType == IntentType.Defend) ? 1 : 0;
        return new VisibleIntent
        {
            Kind = kind,
            Damage = damage,
            Hits = hits,
            Block = block,
            IntentFlags = intentFlags
        };
    }

    private CardToken ProjectCard(CardModel card, bool playable)
    {
        CardCostKind costKind;
        short cost;
        if (card.EnergyCost.CostsX)
        {
            costKind = CardCostKind.X;
            cost = 0;
        }
        else if (card.Keywords.Contains(CardKeyword.Unplayable))
        {
            costKind = CardCostKind.Unplayable;
            cost = -1;
        }
        else
        {
            costKind = CardCostKind.Normal;
            cost = (short)Math.Clamp(card.EnergyCost.GetAmountToSpend(), short.MinValue, short.MaxValue);
        }

        int previewDamage = 0;
        int previewBlock = 0;
        byte previewHits = 0;
        if (card.DynamicVars.TryGetValue("Damage", out DynamicVar? dmgVar))
        {
            previewDamage = (int)dmgVar.PreviewValue;
            previewHits = 1;
        }
        if (card.DynamicVars.TryGetValue("Repeat", out DynamicVar? repVar) && previewHits > 0)
        {
            previewHits = (byte)Math.Clamp((int)repVar.PreviewValue, 1, byte.MaxValue);
        }
        if (card.DynamicVars.TryGetValue("Block", out DynamicVar? blkVar))
        {
            previewBlock = (int)blkVar.PreviewValue;
        }

        uint flags = 0;
        foreach (CardKeyword kw in card.Keywords)
        {
            int bit = (int)kw;
            if (bit >= 0 && bit < 32)
            {
                flags |= 1u << bit;
            }
        }

        return new CardToken
        {
            CardId = VocabId(card.Id),
            UpgradeLevel = (byte)Math.Clamp(card.CurrentUpgradeLevel, 0, byte.MaxValue),
            CostKind = costKind,
            Cost = cost,
            TargetKind = MapTargetType(card.TargetType),
            Playable = playable ? (byte)1 : (byte)0,
            PreviewDamage = previewDamage,
            PreviewBlock = previewBlock,
            PreviewHits = previewHits,
            Flags = flags,
            EnchantmentId = card.Enchantment != null ? VocabId(card.Enchantment.Id) : (ushort)0,
            AfflictionId = card.Affliction != null ? VocabId(card.Affliction.Id) : (ushort)0
        };
    }

    private static uint ComputeEventOptionFlags(MegaCrit.Sts2.Core.Events.EventOption option, Player localPlayer)
    {
        uint flags = 0;
        try
        {
            if (option.WillKillPlayer != null && option.WillKillPlayer(localPlayer))
            {
                flags |= 1u << 0;
            }
        }
        catch { }

        if (option.Relic != null)
        {
            flags |= 1u << 1;
        }

        if (option.Description?.Variables != null)
        {
            foreach (string rawVarKey in option.Description.Variables.Keys)
            {
                string key = rawVarKey.ToUpperInvariant();
                if (key.Contains("RELIC", StringComparison.Ordinal)) flags |= 1u << 1;
                if (key.Contains("HPLOSS", StringComparison.Ordinal) ||
                    key.Contains("LOSEHP", StringComparison.Ordinal) ||
                    key.Contains("DAMAGE", StringComparison.Ordinal)) flags |= 1u << 2;
                if (key.Contains("HEAL", StringComparison.Ordinal) ||
                    key.Contains("MAXHP", StringComparison.Ordinal)) flags |= 1u << 3;
                if (key.Contains("GOLDCOST", StringComparison.Ordinal) ||
                    key.Contains("GOLDLOSS", StringComparison.Ordinal) ||
                    key.Contains("COST", StringComparison.Ordinal)) flags |= 1u << 4;
                else if (key.Contains("GOLD", StringComparison.Ordinal)) flags |= 1u << 5;
                if (key.Contains("CURSE", StringComparison.Ordinal)) flags |= 1u << 6;
                if (key.Contains("CARD", StringComparison.Ordinal) ||
                    key.Contains("UPGRADE", StringComparison.Ordinal) ||
                    key.Contains("TRANSFORM", StringComparison.Ordinal) ||
                    key.Contains("REMOVE", StringComparison.Ordinal)) flags |= 1u << 7;
            }
        }

        string textKey = option.TextKey ?? string.Empty;
        if (textKey.Length > 0)
        {
            string upperKey = textKey.ToUpperInvariant();
            if (upperKey.Contains("CURSE", StringComparison.Ordinal)) flags |= 1u << 6;
            if (upperKey.Contains("UPGRADE", StringComparison.Ordinal) ||
                upperKey.Contains("REMOVE", StringComparison.Ordinal) ||
                upperKey.Contains("TRANSFORM", StringComparison.Ordinal)) flags |= 1u << 7;

            uint acc = 2166136261u;
            for (int i = 0; i < textKey.Length; i++)
            {
                acc ^= textKey[i];
                acc *= 16777619u;
            }
            uint bucket = (acc % 255u) + 1u;
            flags |= (bucket & 0xFFu) << 8;
        }
        return flags;
    }

    private (MapState Map, Dictionary<MapCoord, int> CoordToCanonicalIndex) ProjectMap(RunState runState)
    {
        var coordToIndex = new Dictionary<MapCoord, int>();
        ActMap? actMap = runState.Map;
        if (actMap == null)
        {
            return (new MapState(), coordToIndex);
        }

        var visitedSet = new HashSet<MapCoord>(runState.VisitedMapCoords);
        var pointList = new List<MapPoint>();
        var seenCoords = new HashSet<MapCoord>();

        if (actMap.StartingMapPoint != null && seenCoords.Add(actMap.StartingMapPoint.coord))
            pointList.Add(actMap.StartingMapPoint);
        foreach (MapPoint pt in actMap.GetAllMapPoints())
            if (seenCoords.Add(pt.coord)) pointList.Add(pt);
        if (actMap.BossMapPoint != null && seenCoords.Add(actMap.BossMapPoint.coord))
            pointList.Add(actMap.BossMapPoint);
        if (actMap.SecondBossMapPoint != null && seenCoords.Add(actMap.SecondBossMapPoint.coord))
            pointList.Add(actMap.SecondBossMapPoint);

        pointList.Sort((a, b) =>
        {
            int c = a.coord.row.CompareTo(b.coord.row);
            if (c != 0) return c;
            c = a.coord.col.CompareTo(b.coord.col);
            if (c != 0) return c;
            c = ((byte)MapPointKind(a.PointType)).CompareTo((byte)MapPointKind(b.PointType));
            if (c != 0) return c;
            return (visitedSet.Contains(a.coord) ? 1 : 0).CompareTo(visitedSet.Contains(b.coord) ? 1 : 0);
        });

        if (pointList.Count > ObservationLimits.MaxMapNodes)
        {
            pointList = pointList.Take(ObservationLimits.MaxMapNodes).ToList();
        }

        var nodes = new List<MapNodeToken>(pointList.Count);
        for (int i = 0; i < pointList.Count; i++)
        {
            MapPoint pt = pointList[i];
            coordToIndex[pt.coord] = i;
            nodes.Add(new MapNodeToken
            {
                Col = (byte)Math.Clamp(pt.coord.col, 0, byte.MaxValue),
                Row = (byte)Math.Clamp(pt.coord.row, 0, byte.MaxValue),
                Kind = MapPointKind(pt.PointType),
                Visited = visitedSet.Contains(pt.coord) ? (byte)1 : (byte)0
            });
        }

        var edges = new List<MapEdge>();
        foreach (MapPoint pt in pointList)
        {
            if (!coordToIndex.TryGetValue(pt.coord, out int fromIdx)) continue;
            foreach (MapPoint child in pt.Children)
            {
                if (edges.Count >= ObservationLimits.MaxMapEdges) break;
                if (coordToIndex.TryGetValue(child.coord, out int toIdx))
                {
                    edges.Add(new MapEdge { FromLocal = (ushort)fromIdx, ToLocal = (ushort)toIdx });
                }
            }
        }

        ushort currentNode = ObservationLimits.NoMapNode;
        if (runState.CurrentMapCoord.HasValue &&
            coordToIndex.TryGetValue(runState.CurrentMapCoord.Value, out int curIdx))
        {
            currentNode = (ushort)curIdx;
        }

        return (new MapState { Nodes = nodes, Edges = edges, CurrentNode = currentNode }, coordToIndex);
    }

    private static CardTargetKind MapTargetType(TargetType targetType) => targetType switch
    {
        TargetType.None => CardTargetKind.None,
        TargetType.Self => CardTargetKind.Self,
        TargetType.AnyEnemy => CardTargetKind.Enemy,
        TargetType.AllEnemies => CardTargetKind.AllEnemies,
        TargetType.RandomEnemy => CardTargetKind.AllEnemies,
        TargetType.AnyPlayer => CardTargetKind.AnyPlayer,
        TargetType.AnyAlly => CardTargetKind.Ally,
        TargetType.AllAllies => CardTargetKind.AllAllies,
        _ => CardTargetKind.Other
    };

    private static MapNodeKind MapPointKind(MapPointType pointType) => pointType switch
    {
        MapPointType.Monster => MapNodeKind.Monster,
        MapPointType.Elite => MapNodeKind.Elite,
        MapPointType.Boss => MapNodeKind.Boss,
        MapPointType.RestSite => MapNodeKind.RestSite,
        MapPointType.Shop => MapNodeKind.Shop,
        MapPointType.Treasure => MapNodeKind.Treasure,
        MapPointType.Unknown => MapNodeKind.Event,
        MapPointType.Ancient => MapNodeKind.Ancient,
        _ => MapNodeKind.Unknown
    };

    private ushort VocabId(ModelId id) => _vocab.GetModelId(id.Category, id.Entry);
}
