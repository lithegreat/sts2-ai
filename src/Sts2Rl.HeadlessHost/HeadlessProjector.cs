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

using Sts2Rl.SharedProjection;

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
internal sealed partial class HeadlessProjector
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
        // 2) On Reward / Treasure screens, mask Proceed/Skip while free claimable Gold or Relic rewards remain.
        // 3) Mask strictly dominated DiscardPotion when other legal actions exist and no potion
        //    replacement opportunity (full belt + PotionReward/ShopPotion) is present.
        ApplyFairPlayDominatedActionFilter(decision.Kind, screenKind, options, potionTokens, player, mask);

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
        DecisionKind decisionKind,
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
            bool hasClaimableRelic = false;
            for (int i = 0; i < options.Count; i++)
            {
                OptionToken o = options[i];
                if (o.Enabled != 1 || o.OptionKind != OptionKind.RelicReward) continue;
                int aid = ActionSpace.SelectOption(i);
                if (!mask[aid]) continue;
                hasClaimableRelic = true;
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
            bool hasEctoplasm = false;
            if (_ectoplasmRelicId != 0)
            {
                foreach (RelicModel r in player.Relics)
                {
                    if (VocabId(r.Id) == _ectoplasmRelicId) { hasEctoplasm = true; break; }
                }
            }
            if (hasGoldRelic && !hasEctoplasm)
            {
                for (int i = 0; i < options.Count; i++)
                {
                    if (options[i].OptionKind == OptionKind.GoldReward)
                    {
                        mask[ActionSpace.SelectOption(i)] = false;
                    }
                }
            }
            bool hasClaimableGold = false;
            if (!hasEctoplasm)
            {
                for (int i = 0; i < options.Count; i++)
                {
                    if (options[i].Enabled == 1 && options[i].OptionKind == OptionKind.GoldReward && mask[ActionSpace.SelectOption(i)])
                    {
                        hasClaimableGold = true;
                        break;
                    }
                }
            }
            if (decisionKind is DecisionKind.Reward or DecisionKind.Treasure && (hasClaimableGold || hasClaimableRelic))
            {
                for (int i = 0; i < options.Count; i++)
                {
                    if (options[i].OptionKind is OptionKind.Proceed or OptionKind.Skip)
                    {
                        mask[ActionSpace.SelectOption(i)] = false;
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


    private PlayerState ProjectPlayer(Player player, PlayerCombatState? pcs, List<PotionToken> potionTokens)
        => SharedGameProjection.ProjectPlayer(_vocab, player, pcs, potionTokens);

    private CombatView ProjectCombat(CombatState? combatState, PlayerCombatState? pcs, List<CardToken> handTokens, List<Creature> allies, List<Creature> enemies)
        => SharedGameProjection.ProjectCombat(
            _vocab, combatState, pcs, handTokens, allies, enemies,
            enemyPassive: ComputeEnemyPassiveDamage,
            targetPreviews: pcs != null ? ComputeHandTargetPreviews(pcs, handTokens, enemies) : null,
            enemyForecast: ComputeEnemyPatternForecast);

    private CardToken ProjectCard(CardModel card, bool playable)
        => SharedGameProjection.ProjectCard(_vocab, card, playable);

    private static uint ComputeEventOptionFlags(MegaCrit.Sts2.Core.Events.EventOption option, Player localPlayer)
        => SharedGameProjection.ComputeEventOptionFlags(option, localPlayer);

    private (MapState Map, Dictionary<MapCoord, int> CoordToCanonicalIndex) ProjectMap(RunState runState)
        => SharedGameProjection.ProjectMap(runState);

    private static CardTargetKind MapTargetType(TargetType targetType)
        => SharedGameProjection.MapTargetType(targetType);

    private ushort VocabId(ModelId id) => SharedGameProjection.VocabId(_vocab, id);
}
